# -*- coding: utf-8 -*-
"""
CWRU 轴承故障诊断模型训练脚本

用法:
    python models/train_cwru.py
    python models/train_cwru.py --epochs 100 --batch_size 64 --lr 0.001

输出格式（供 Streamlit 解析）:
    [PROGRESS] epoch/total train_loss val_loss val_acc
    [METRICS] train_acc=... val_acc=...
    [COMPLETE] best_val_acc=... test_acc=...

模型保存到 models/cwru_cnn_best.pth
"""

import os
import sys
import time
import argparse
import json
import warnings
import numpy as np

# 将项目根目录加入 path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from data.data_loader import load_cwru_data
from models.cwru_cnn import CWRU_CNN
from models.baseline_models import evaluate_cwru_baselines, plot_confusion_matrix

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="CWRU 轴承故障诊断模型训练")
    parser.add_argument("--epochs", type=int, default=80, help="最大训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--patience", type=int, default=15, help="早停耐心值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default="cpu",
                        help="设备 (cpu/cuda)")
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
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = criterion(logits, y)
        total_loss += loss.item() * X.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += X.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    acc = correct / total
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    return total_loss / total, acc, precision, recall, f1, all_preds, all_labels


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"[INFO] 设备: {device}")

    # ---- 加载数据 ----
    print("[INFO] 加载 CWRU 轴承数据...")
    data = load_cwru_data(test_size=0.15, val_size=0.15, random_state=args.seed)

    train_set = TensorDataset(data['X_train'], data['y_train'])
    val_set = TensorDataset(data['X_val'], data['y_val'])
    test_set = TensorDataset(data['X_test'], data['y_test'])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    print(f"[INFO] 训练集: {len(train_set)}, 验证集: {len(val_set)}, "
          f"测试集: {len(test_set)}")
    print(f"[INFO] 类别: {data['class_names']}")

    # ---- 创建模型 ----
    model = CWRU_CNN(
        in_channels=data['input_shape'][0],
        num_classes=data['num_classes'],
        dropout=0.4,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 模型参数量: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7, verbose=False
    )

    # ---- 训练循环 ----
    best_val_acc = 0.0
    best_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

    print(f"[INFO] 开始训练, 最大 {args.epochs} 轮, 早停耐心 {args.patience}")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, val_prec, val_rec, val_f1, _, _ = evaluate(
            model, val_loader, criterion, device
        )

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        scheduler.step(val_loss)

        # 输出进度（供 Streamlit 解析）
        print(f"[PROGRESS] {epoch}/{args.epochs} "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            print(f"[INFO] 新的最佳模型 (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"[INFO] 早停于第 {epoch} 轮 (最佳 val_acc={best_val_acc:.4f})")
            break

    train_time = time.time() - t0
    print(f"[INFO] 训练用时: {train_time:.1f} 秒")

    # ---- 恢复最佳模型并测试 ----
    if best_state is None:
        print("[ERR] 训练异常：未能找到最佳模型，请检查数据或增大训练轮数")
        sys.exit(1)
    model.load_state_dict(best_state)
    test_loss, test_acc, test_prec, test_rec, test_f1, test_preds, test_labels = evaluate(
        model, test_loader, criterion, device
    )
    cm = confusion_matrix(test_labels, test_preds)

    print(f"[METRICS] test_acc={test_acc:.4f} test_precision={test_prec:.4f} "
          f"test_recall={test_rec:.4f} test_f1={test_f1:.4f}")
    print(f"[COMPLETE] best_val_acc={best_val_acc:.4f} test_acc={test_acc:.4f} "
          f"train_time={train_time:.1f}")

    # ---- 输出各类别详细指标 ----
    per_class_prec, per_class_rec, per_class_f1, _ = precision_recall_fscore_support(
        test_labels, test_preds, labels=list(range(data['num_classes'])),
        zero_division=0
    )
    print("[PER_CLASS]")
    for i, name in enumerate(data['class_names']):
        print(f"  {name}: precision={per_class_prec[i]:.4f} "
              f"recall={per_class_rec[i]:.4f} f1={per_class_f1[i]:.4f} "
              f"support={(np.array(test_labels) == i).sum()}")

    # ---- 传统方法对比 ----
    print("\n" + "=" * 60)
    print("传统机器学习方法对比")
    print("=" * 60)
    try:
        baselines = evaluate_cwru_baselines(
            data['X_train'].numpy(), data['y_train'].numpy(),
            data['X_val'].numpy(), data['y_val'].numpy(),
            data['X_test'].numpy(), data['y_test'].numpy(),
            data['class_names'],
            verbose=True,
        )

        # 更新对比表中的 CNN 结果
        table = baselines['comparison_text']
        table = table.replace(
            f"{'1D-CNN (Ours)':<20} {'?':>8} {'?':>8} {'?':>8} {'?':>8} {'?':>10}",
            f"{'1D-CNN (Ours)':<20} {test_acc:>8.4f} {test_prec:>8.4f} {test_rec:>8.4f} {test_f1:>8.4f} {train_time:>9.1f}s"
        )
        print(table)

        # 保存 CNN 混淆矩阵图
        cm_fig = plot_confusion_matrix(
            cm, data['class_names'],
            title=f"1D-CNN 混淆矩阵 (准确率 {test_acc*100:.1f}%)"
        )
        cm_fig.savefig(os.path.join(os.path.dirname(__file__), "cwru_cnn_confusion.png"),
                       dpi=150, bbox_inches='tight')
        print("[OK] CNN 混淆矩阵已保存至 models/cwru_cnn_confusion.png")

        # 保存 SVM 混淆矩阵
        svm_cm_fig = plot_confusion_matrix(
            baselines['SVM']['confusion_matrix'], data['class_names'],
            title=f"SVM (RBF) 混淆矩阵 (准确率 {baselines['SVM']['acc']*100:.1f}%)"
        )
        svm_cm_fig.savefig(os.path.join(os.path.dirname(__file__), "cwru_svm_confusion.png"),
                           dpi=150, bbox_inches='tight')

        # 保存 RF 混淆矩阵
        rf_cm_fig = plot_confusion_matrix(
            baselines['RandomForest']['confusion_matrix'], data['class_names'],
            title=f"Random Forest 混淆矩阵 (准确率 {baselines['RandomForest']['acc']*100:.1f}%)"
        )
        rf_cm_fig.savefig(os.path.join(os.path.dirname(__file__), "cwru_rf_confusion.png"),
                          dpi=150, bbox_inches='tight')

        print("[OK] 所有混淆矩阵已保存")
    except Exception as e:
        print(f"[WARN] 传统方法对比失败 (不影响 CNN 模型): {e}")

    # ---- 保存模型 ----
    save_path = os.path.join(os.path.dirname(__file__), "cwru_cnn_best.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': data['class_names'],
        'input_shape': data['input_shape'],
        'num_classes': data['num_classes'],
        'val_acc': best_val_acc,
        'test_acc': test_acc,
        'test_precision': test_prec,
        'test_recall': test_rec,
        'test_f1': test_f1,
        'confusion_matrix': cm,
        'history': history,
        'args': vars(args),
    }, save_path)
    print(f"[OK] 模型已保存至: {save_path}")

    if test_acc < 0.85:
        print(f"[WARN] 测试准确率 {test_acc*100:.1f}% 低于 85% 目标")
    return 0


if __name__ == "__main__":
    sys.exit(main())
