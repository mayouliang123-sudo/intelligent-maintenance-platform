# -*- coding: utf-8 -*-
"""
NASA C-MAPSS 发动机剩余寿命预测模型训练脚本

用法:
    python models/train_cmapss.py
    python models/train_cmapss.py --epochs 80 --batch_size 128 --lr 0.001

输出格式（供 Streamlit 解析）:
    [PROGRESS] epoch/total train_loss val_loss val_rmse
    [METRICS] train_rmse=... val_rmse=... test_rmse=... test_mae=...
    [COMPLETE] best_val_rmse=... test_rmse=...

模型保存到 models/cmapss_lstm_best.pth
"""

import os
import sys
import time
import argparse
import json
import warnings
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data.data_loader import load_cmapss_data
from models.cmapss_lstm import CMAPSS_CNN_LSTM
from models.baseline_models import evaluate_cmapss_baselines

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="C-MAPSS RUL预测模型训练")
    parser.add_argument("--dataset", type=str, default="FD001",
                        choices=["FD001", "FD002"],
                        help="数据集: FD001(单工况) / FD002(6工况)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="最大训练轮数 (默认: FD001=80, FD002=120)")
    parser.add_argument("--batch_size", type=int, default=128, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--patience", type=int, default=None,
                        help="早停耐心值 (默认: FD001=10, FD002=15)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default="cpu", help="设备")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred="auto"):
    if preferred == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total = 0.0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device).float()
        optimizer.zero_grad()
        pred = model(X).squeeze(-1)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        total += X.size(0)
    return total_loss / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total = 0.0, 0
    all_preds, all_labels = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device).float()
        pred = model(X).squeeze(-1)
        loss = criterion(pred, y)
        total_loss += loss.item() * X.size(0)
        total += X.size(0)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    preds = np.array(all_preds)
    labels = np.array(all_labels)
    rmse = np.sqrt(np.mean((preds - labels) ** 2))
    mae = np.mean(np.abs(preds - labels))
    return total_loss / total, rmse, mae, preds, labels


def cmapss_score(pred, true):
    """
    C-MAPSS 竞赛评分函数（不对称损失）
    过早预测（pred < true）惩罚较轻，过晚预测（pred > true）惩罚更重
    """
    d = pred - true
    score = np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1))
    return score


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    # FD002 默认参数调整
    ds = args.dataset
    if args.epochs is None:
        args.epochs = 80 if ds == "FD001" else 120
    if args.patience is None:
        args.patience = 10 if ds == "FD001" else 15

    print(f"[INFO] 设备: {device}")
    print(f"[INFO] 数据集: {ds}")

    # ---- 加载数据 ----
    print(f"[INFO] 加载 C-MAPSS {ds} 发动机数据...")
    data = load_cmapss_data(dataset=ds, test_size=0.15, random_state=args.seed)

    train_set = TensorDataset(data['X_train'], data['y_train'])
    val_set = TensorDataset(data['X_val'], data['y_val'])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    print(f"[INFO] 训练集: {len(train_set)}, 验证集: {len(val_set)}")
    print(f"[INFO] 特征数: {data['n_features']}, 时间窗: {data['window']}")
    print(f"[INFO] 测试引擎数: {len(data['test_engine_ids'])}")
    print(f"[INFO] RUL 标签范围: [{data['y_train'].min():.0f}, "
          f"{data['y_train'].max():.0f}]")

    # ---- 创建模型 ----
    model = CMAPSS_CNN_LSTM(
        n_features=data['n_features'],
        window=data['window'],
        lstm_hidden=128,
        lstm_layers=2,
        dropout=0.3,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 模型参数量: {total_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    # ---- 训练循环 ----
    best_val_rmse = float('inf')
    best_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_rmse': []}

    print(f"[INFO] 开始训练, 最大 {args.epochs} 轮, 早停耐心 {args.patience}")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_rmse, val_mae, _, _ = evaluate(
            model, val_loader, criterion, device
        )

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_rmse'].append(val_rmse)

        scheduler.step()

        print(f"[PROGRESS] {epoch}/{args.epochs} "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_rmse={val_rmse:.2f} val_mae={val_mae:.2f}")

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            print(f"[INFO] 新的最佳模型 (val_rmse={val_rmse:.2f})")
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"[INFO] 早停于第 {epoch} 轮 (最佳 val_rmse={best_val_rmse:.2f})")
            break

    train_time = time.time() - t0
    print(f"[INFO] 训练用时: {train_time:.1f} 秒")

    # ---- 恢复最佳模型 ----
    if best_state is None:
        print("[ERR] 训练异常：未能找到最佳模型，请检查数据或增大训练轮数")
        sys.exit(1)
    model.load_state_dict(best_state)

    # ---- 测试集评估 ----
    test_set = TensorDataset(data['X_test'],
                             data['y_test'] if data['y_test'] is not None
                             else torch.zeros(len(data['X_test'])))
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    if data['y_test'] is not None:
        _, test_rmse, test_mae, test_preds, test_labels = evaluate(
            model, test_loader, criterion, device
        )
        test_score = cmapss_score(test_preds, test_labels)
        print(f"[METRICS] test_rmse={test_rmse:.2f} test_mae={test_mae:.2f} "
              f"test_score={test_score:.1f}")
        print(f"[COMPLETE] best_val_rmse={best_val_rmse:.2f} "
              f"test_rmse={test_rmse:.2f} train_time={train_time:.1f}")
    else:
        test_rmse = None
        test_mae = None
        print("[INFO] 无可用的测试集 RUL 标签，跳过测试评估")

    # ---- 传统方法对比 ----
    if data['y_test'] is not None and test_rmse is not None:
        print("\n" + "=" * 60)
        print("传统机器学习方法对比")
        print("=" * 60)
        try:
            baselines = evaluate_cmapss_baselines(
                data['X_train'].numpy(), data['y_train'].numpy(),
                data['X_val'].numpy(), data['y_val'].numpy(),
                data['X_test'].numpy(), data['y_test'].numpy(),
                verbose=True,
            )
            table = baselines['comparison_text']
            table = table.replace(
                f"{'CNN-LSTM (Ours)':<25} {'?':>8} {'?':>8} {'?':>10}",
                f"{'CNN-LSTM (Ours)':<25} {test_rmse:>8.2f} {test_mae:>8.2f} {train_time:>9.1f}s"
            )
            print(table)
        except Exception as e:
            print(f"[WARN] 传统方法对比失败: {e}")
    else:
        print("[INFO] 测试集 RUL 标签不可用，跳过传统方法对比")

    # ---- 保存模型 ----
    model_name = f"cmapss_lstm_{ds.lower()}_best.pth"
    save_path = os.path.join(os.path.dirname(__file__), model_name)
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_features': data['n_features'],
        'window': data['window'],
        'dataset': ds,
        'best_val_rmse': best_val_rmse,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'history': history,
        'args': vars(args),
    }, save_path)
    print(f"[OK] 模型已保存至: {save_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
