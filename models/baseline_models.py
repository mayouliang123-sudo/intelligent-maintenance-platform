# -*- coding: utf-8 -*-
"""
传统机器学习基线模型

用于与深度学习模型对比，证明深度学习在此任务上的优势。
- CWRU 分类: SVM (RBF), Random Forest
- C-MAPSS 回归: SVR (RBF), Random Forest Regressor

所有模型的输入均为展平后的特征向量（CNN/LSTM 不需要扁平化，这是传统方法
天生的劣势，但也正是对比的意义所在——证明深度特征提取的价值）。
"""

import numpy as np
import time
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              confusion_matrix, mean_squared_error, mean_absolute_error)
from sklearn.preprocessing import StandardScaler


def evaluate_cwru_baselines(X_train, y_train, X_val, y_val, X_test, y_test,
                             class_names, verbose=True):
    """
    在 CWRU 数据集上评估 SVM 和 Random Forest。

    Parameters
    ----------
    X_train, y_train : numpy arrays — 训练集（展平后的 2D 数据）
    X_val, y_val : numpy arrays — 验证集
    X_test, y_test : numpy arrays — 测试集
    class_names : list — 类别名称
    verbose : bool — 是否打印详细信息

    Returns
    -------
    results : dict
        {
            'SVM': {metrics},
            'RandomForest': {metrics},
            'CNN': {metrics},  # placeholder, filled by caller
            'comparison_table': str,
        }
    """
    results = {}

    # 展平数据（传统方法需要 2D 输入）
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    # 合并训练+验证作为训练集（传统方法不需要验证集调参，用全部数据更好）
    X_all_train = np.vstack([X_train_flat, X_val_flat])
    y_all_train = np.hstack([y_train, y_val])

    # 标准化（SVM 对尺度敏感）
    scaler = StandardScaler()
    X_all_train = scaler.fit_transform(X_all_train)
    X_test_scaled = scaler.transform(X_test_flat)

    # ---- SVM ----
    if verbose:
        print("[BASELINE] 训练 SVM (RBF kernel)...")
    t0 = time.time()
    svm = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42, probability=True)
    svm.fit(X_all_train, y_all_train)
    svm_train_time = time.time() - t0

    svm_preds = svm.predict(X_test_scaled)
    svm_acc = accuracy_score(y_test, svm_preds)
    svm_prec, svm_rec, svm_f1, _ = precision_recall_fscore_support(
        y_test, svm_preds, average='macro', zero_division=0
    )
    svm_cm = confusion_matrix(y_test, svm_preds)

    results['SVM'] = {
        'name': 'SVM (RBF)',
        'acc': svm_acc,
        'precision': svm_prec,
        'recall': svm_rec,
        'f1': svm_f1,
        'train_time': svm_train_time,
        'confusion_matrix': svm_cm,
        'predictions': svm_preds,
    }
    if verbose:
        print(f"  [OK] SVM: acc={svm_acc:.4f}, f1={svm_f1:.4f}, "
              f"time={svm_train_time:.2f}s")

    # ---- Random Forest ----
    if verbose:
        print("[BASELINE] 训练 Random Forest (100 trees)...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_all_train, y_all_train)
    rf_train_time = time.time() - t0

    rf_preds = rf.predict(X_test_scaled)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_prec, rf_rec, rf_f1, _ = precision_recall_fscore_support(
        y_test, rf_preds, average='macro', zero_division=0
    )
    rf_cm = confusion_matrix(y_test, rf_preds)

    results['RandomForest'] = {
        'name': 'Random Forest',
        'acc': rf_acc,
        'precision': rf_prec,
        'recall': rf_rec,
        'f1': rf_f1,
        'train_time': rf_train_time,
        'confusion_matrix': rf_cm,
        'predictions': rf_preds,
    }
    if verbose:
        print(f"  [OK] RandomForest: acc={rf_acc:.4f}, f1={rf_f1:.4f}, "
              f"time={rf_train_time:.2f}s")

    # ---- 对比表 ----
    comparison = []
    comparison.append("=" * 70)
    comparison.append("CWRU 模型对比: 深度学习 vs 传统方法")
    comparison.append("=" * 70)
    comparison.append(f"{'模型':<20} {'准确率':>8} {'精确率':>8} {'召回率':>8} {'F1':>8} {'训练时间':>10}")
    comparison.append("-" * 70)

    # CNN 结果由调用者填入（先放占位）
    comparison.append(f"{'1D-CNN (Ours)':<20} {'?':>8} {'?':>8} {'?':>8} {'?':>8} {'?':>10}")
    comparison.append(f"{'SVM (RBF)':<20} {svm_acc:>8.4f} {svm_prec:>8.4f} {svm_rec:>8.4f} {svm_f1:>8.4f} {svm_train_time:>9.2f}s")
    comparison.append(f"{'Random Forest':<20} {rf_acc:>8.4f} {rf_prec:>8.4f} {rf_rec:>8.4f} {rf_f1:>8.4f} {rf_train_time:>9.2f}s")
    comparison.append("-" * 70)
    comparison.append("注: CNN 需要 1D 卷积结构，传统方法使用展平的 1024 维向量")
    comparison.append("")

    results['comparison_text'] = "\n".join(comparison)
    results['class_names'] = class_names

    return results


def evaluate_cmapss_baselines(X_train, y_train, X_val, y_val, X_test, y_test,
                               verbose=True):
    """
    在 C-MAPSS 数据集上评估 SVR 和 Random Forest Regressor。

    Parameters
    ----------
    X_train, y_train : numpy arrays — 训练集 (N, window, features)
    X_val, y_val : numpy arrays — 验证集
    X_test, y_test : numpy arrays or None — 测试集
    verbose : bool

    Returns
    -------
    results : dict — 同 evaluate_cwru_baselines 结构
    """
    results = {}

    # 展平窗口维度
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    X_all_train = np.vstack([X_train_flat, X_val_flat])
    y_all_train = np.hstack([y_train, y_val])

    # 标准化
    scaler = StandardScaler()
    X_all_train = scaler.fit_transform(X_all_train)
    X_test_scaled = scaler.transform(X_test_flat)

    # ---- SVR ----
    if verbose:
        print("[BASELINE] 训练 SVR (RBF kernel) — 数据量较大，可能需要几分钟...")
    t0 = time.time()
    # 使用子采样加速（SVR 复杂度 O(n^2)）
    sample_size = min(5000, len(X_all_train))
    indices = np.random.RandomState(42).choice(len(X_all_train), sample_size, replace=False)
    svr = SVR(kernel='rbf', C=10.0, gamma='scale', epsilon=0.1)
    svr.fit(X_all_train[indices], y_all_train[indices])
    svr_train_time = time.time() - t0

    svr_preds = svr.predict(X_test_scaled)
    svr_rmse = np.sqrt(mean_squared_error(y_test, svr_preds))
    svr_mae = mean_absolute_error(y_test, svr_preds)

    results['SVR'] = {
        'name': 'SVR (RBF)',
        'rmse': svr_rmse,
        'mae': svr_mae,
        'train_time': svr_train_time,
        'predictions': svr_preds,
    }
    if verbose:
        print(f"  [OK] SVR: rmse={svr_rmse:.2f}, mae={svr_mae:.2f}, "
              f"time={svr_train_time:.1f}s")

    # ---- Random Forest Regressor ----
    if verbose:
        print("[BASELINE] 训练 Random Forest Regressor...")
    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_all_train, y_all_train)
    rf_train_time = time.time() - t0

    rf_preds = rf.predict(X_test_scaled)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_mae = mean_absolute_error(y_test, rf_preds)

    results['RandomForest'] = {
        'name': 'Random Forest',
        'rmse': rf_rmse,
        'mae': rf_mae,
        'train_time': rf_train_time,
        'predictions': rf_preds,
    }
    if verbose:
        print(f"  [OK] RandomForest: rmse={rf_rmse:.2f}, mae={rf_mae:.2f}, "
              f"time={rf_train_time:.1f}s")

    # ---- 对比表 ----
    comparison = []
    comparison.append("=" * 70)
    comparison.append("C-MAPSS 模型对比: 深度学习 vs 传统方法")
    comparison.append("=" * 70)
    comparison.append(f"{'模型':<25} {'RMSE':>8} {'MAE':>8} {'训练时间':>10}")
    comparison.append("-" * 70)
    comparison.append(f"{'CNN-LSTM (Ours)':<25} {'?':>8} {'?':>8} {'?':>10}")
    comparison.append(f"{'SVR (RBF)':<25} {svr_rmse:>8.2f} {svr_mae:>8.2f} {svr_train_time:>9.1f}s")
    comparison.append(f"{'Random Forest':<25} {rf_rmse:>8.2f} {rf_mae:>8.2f} {rf_train_time:>9.1f}s")
    comparison.append("-" * 70)
    comparison.append("注: CNN-LSTM 利用时序结构，传统方法展平 30x17=510 维向量")
    comparison.append("")

    results['comparison_text'] = "\n".join(comparison)

    return results


def plot_confusion_matrix(cm, class_names, title="混淆矩阵"):
    """
    绘制混淆矩阵热力图。

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    # 尝试使用中文字体
    for font_name in ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'sans-serif']:
        try:
            plt.rcParams['font.family'] = font_name
            break
        except Exception:
            continue
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')

    # 标注数字
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text_color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color=text_color, fontsize=14, fontweight='bold')

    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)

    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    return fig
