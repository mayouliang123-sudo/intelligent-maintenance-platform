# -*- coding: utf-8 -*-
"""
统一数据加载与预处理模块

提供两个核心函数：
- load_cwru_data(): 加载 CWRU 轴承振动数据 -> 滑窗分段 -> 分层分割
- load_cmapss_data(): 加载 NASA C-MAPSS 发动机数据 -> 特征选择 -> 滑窗 -> RUL标签

返回 PyTorch Tensor，可直接用于模型训练。
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch

from data.config import (
    DATA_DIR, CWRU_DIR, CMAPSS_DIR,
    CWRU_FILES, FAULT_CLASS_TO_IDX, FAULT_CLASSES,
    CWRU_SEGMENT_LEN, CWRU_SEGMENT_STEP,
    CMAPSS_USEFUL_SENSORS, CMAPSS_WINDOW, CMAPSS_RUL_CAP,
    CMAPSS_COLUMNS, CMAPSS_DATASETS,
)


# ============================================================================
# CWRU 轴承数据加载
# ============================================================================

def load_cwru_data(segment_len=None, step=None, test_size=0.15, val_size=0.15,
                   random_state=42):
    """
    加载 CWRU 轴承振动数据，进行滑窗分段和分层分割。

    Parameters
    ----------
    segment_len : int
        每段切片长度（默认使用 config.CWRU_SEGMENT_LEN = 1024）
    step : int
        相邻切片步长（默认使用 config.CWRU_SEGMENT_STEP = 512，50% 重叠）
    test_size : float
        测试集比例（默认 0.15）
    val_size : float
        验证集占训练集比例（默认 0.15，即总数据的 ~12.75%）
    random_state : int
        随机种子

    Returns
    -------
    data : dict
        {
            'X_train': Tensor (N, 1, segment_len),
            'y_train': Tensor (N,),
            'X_val':   Tensor (N, 1, segment_len),
            'y_val':   Tensor (N,),
            'X_test':  Tensor (N, 1, segment_len),
            'y_test':  Tensor (N,),
            'class_names': list of str,
            'num_classes': int,
        }
    """
    from scipy.io import loadmat

    if segment_len is None:
        segment_len = CWRU_SEGMENT_LEN
    if step is None:
        step = CWRU_SEGMENT_STEP

    signals = []
    labels = []

    for file_id_str, fault_name in CWRU_FILES.items():
        mat_path = os.path.join(CWRU_DIR, f"{file_id_str}.mat")
        if not os.path.exists(mat_path):
            print(f"[WARN] 文件不存在，跳过: {mat_path}")
            continue

        try:
            mat = loadmat(mat_path)
            # 构造 DE 通道键名（如 X105_DE_time）
            de_key = f"X{int(file_id_str):03d}_DE_time"
            if de_key not in mat:
                # 部分文件可能用不同的命名，尝试查找
                de_candidates = [k for k in mat.keys() if k.endswith("_DE_time")]
                if not de_candidates:
                    print(f"[WARN] {file_id_str}.mat 中找不到 DE 通道，跳过")
                    continue
                de_key = de_candidates[0]

            raw_signal = mat[de_key].flatten().astype(np.float32)
        except Exception as e:
            print(f"[ERR] 加载 {file_id_str}.mat 失败: {e}")
            continue

        # 滑窗分段
        n_segments = max(0, (len(raw_signal) - segment_len) // step + 1)
        for i in range(n_segments):
            start = i * step
            segment = raw_signal[start:start + segment_len]
            # 归一化到零均值单位方差（每个片段独立归一化）
            std = np.std(segment)
            if std > 1e-8:
                segment = (segment - np.mean(segment)) / std
            else:
                segment = segment - np.mean(segment)
            signals.append(segment)
            labels.append(FAULT_CLASS_TO_IDX[fault_name])

    X = np.array(signals, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    print(f"[OK] CWRU 数据加载完成: {len(X)} 个样本, {len(FAULT_CLASSES)} 个类别")
    for i, name in enumerate(FAULT_CLASSES):
        count = (y == i).sum()
        print(f"     {name}: {count} 样本")

    # 分层分割: 先分出测试集，再从训练集中分出验证集
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    val_ratio = val_size / (1 - test_size)  # 相对于剩余数据的比例
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
    )

    # 转为 PyTorch Tensor，添加通道维度 (N, 1, segment_len)
    def to_tensor(arr):
        return torch.from_numpy(arr).unsqueeze(1)  # (N, segment_len) -> (N, 1, segment_len)

    data = {
        'X_train': to_tensor(X_train),
        'y_train': torch.from_numpy(y_train),
        'X_val': to_tensor(X_val),
        'y_val': torch.from_numpy(y_val),
        'X_test': to_tensor(X_test),
        'y_test': torch.from_numpy(y_test),
        'class_names': FAULT_CLASSES,
        'num_classes': len(FAULT_CLASSES),
        'input_shape': (1, segment_len),
    }

    print(f"[OK] 数据集分割: 训练={len(X_train)}, 验证={len(X_val)}, 测试={len(X_test)}")
    return data


# ============================================================================
# C-MAPSS 发动机数据加载
# ============================================================================

def load_cmapss_data(dataset="FD001", window=None, rul_cap=None,
                     test_size=0.15, random_state=42):
    """
    加载 NASA C-MAPSS 发动机退化数据。

    Parameters
    ----------
    dataset : str — "FD001" (单工况) 或 "FD002" (多工况, 6种变化)
    window : int — 滑动时间窗长度
    rul_cap : int — RUL 标签封顶值
    test_size : float — 测试集比例
    random_state : int — 随机种子

    Returns
    -------
    data : dict — 包含训练/验证/测试 Tensor 及元信息
    """
    ds_config = CMAPSS_DATASETS.get(dataset, CMAPSS_DATASETS["FD001"])
    if window is None:
        window = ds_config["window"]
    if rul_cap is None:
        rul_cap = ds_config["rul_cap"]

    useful_sensors = ds_config["useful_sensors"]
    # FD002 多工况: 工况设置本身也是重要特征
    feature_cols = ["op_setting_1", "op_setting_2", "op_setting_3"] + useful_sensors

    # ---- 加载训练数据 ----
    train_path = os.path.join(CMAPSS_DIR, f"train_{dataset}.txt")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"训练数据文件不存在: {train_path}")

    # C-MAPSS 文件用 sep='\s+' 读取后共 26 列，col 0 即为 engine_id
    raw_train = pd.read_csv(train_path, sep=r'\s+', header=None)
    raw_train.columns = CMAPSS_COLUMNS  # 直接赋值 26 列名称

    # 提取特征和目标
    train_features = raw_train[feature_cols].values.astype(np.float32)
    engine_ids_train = raw_train["engine_id"].values
    cycles_train = raw_train["cycle"].values

    # 标准化（在整个训练集上拟合）
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)

    # ---- 加载测试数据 ----
    test_path = os.path.join(CMAPSS_DIR, f"test_{dataset}.txt")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"测试数据文件不存在: {test_path}")

    raw_test = pd.read_csv(test_path, sep=r'\s+', header=None)
    raw_test.columns = CMAPSS_COLUMNS

    test_features = raw_test[feature_cols].values.astype(np.float32)
    test_features = scaler.transform(test_features)
    engine_ids_test = raw_test["engine_id"].values

    # ---- 尝试加载真实 RUL ----
    rul_path = os.path.join(CMAPSS_DIR, f"RUL_{dataset}.txt")
    test_rul_true = None
    y_test = None
    if os.path.exists(rul_path):
        test_rul_true = np.loadtxt(rul_path).flatten()
        print(f"[OK] 加载测试集真实 RUL: {len(test_rul_true)} 个引擎")

    # ---- 引擎级别划分训练/验证集 ----
    unique_engines = np.unique(engine_ids_train)
    n_engines = len(unique_engines)
    rng = np.random.RandomState(random_state)
    shuffled = rng.permutation(unique_engines)
    split_idx = int(n_engines * (1 - test_size))
    train_engines = set(shuffled[:split_idx])
    val_engines = set(shuffled[split_idx:])

    # 按引擎构建滑窗数据
    X_tr, y_tr = [], []
    X_va, y_va = [], []

    for eng_id in unique_engines:
        mask = engine_ids_train == eng_id
        eng_data = train_features[mask]
        eng_cycles = cycles_train[mask]
        max_cycle = eng_cycles.max()
        n_samples = len(eng_data)

        for i in range(window - 1, n_samples):
            seq = eng_data[i - window + 1:i + 1]
            rul = min(max_cycle - eng_cycles[i], rul_cap)
            if eng_id in train_engines:
                X_tr.append(seq)
                y_tr.append(rul)
            else:
                X_va.append(seq)
                y_va.append(rul)

    X_train, y_train = np.array(X_tr, dtype=np.float32), np.array(y_tr, dtype=np.float32)
    X_val, y_val = np.array(X_va, dtype=np.float32), np.array(y_va, dtype=np.float32)

    # ---- 构建测试数据（每个引擎取最后一个窗口用于推理） ----
    X_test_list = []
    test_engine_ids_unique = np.unique(engine_ids_test)
    for eng_id in test_engine_ids_unique:
        mask = engine_ids_test == eng_id
        eng_data = test_features[mask]
        n_samples = len(eng_data)
        if n_samples >= window:
            X_test_list.append(eng_data[-window:])
        else:
            # 不够 window 长则用零填充
            padded = np.zeros((window, eng_data.shape[1]), dtype=np.float32)
            padded[-n_samples:] = eng_data
            X_test_list.append(padded)

    X_test_tensor = np.array(X_test_list, dtype=np.float32)

    # 如果有真实 RUL，构建 y_test
    if test_rul_true is not None:
        y_test = test_rul_true.astype(np.float32)

    n_features = len(feature_cols)

    print(f"[OK] C-MAPSS {dataset} 数据加载完成 ({ds_config['description']})")
    print(f"     训练: {len(X_train)} 窗口, 验证: {len(X_val)} 窗口")
    print(f"     测试: {len(X_test_tensor)} 个引擎 (理论 {ds_config['test_engines']} 台)")
    print(f"     特征数: {n_features}, 时间窗: {window}, RUL封顶: {rul_cap}")
    print(f"     工况数: {ds_config['conditions']}")
    if test_rul_true is not None:
        print(f"     测试集真实 RUL 范围: [{test_rul_true.min():.0f}, {test_rul_true.max():.0f}]")

    data = {
        'X_train': torch.from_numpy(X_train),
        'y_train': torch.from_numpy(y_train),
        'X_val': torch.from_numpy(X_val),
        'y_val': torch.from_numpy(y_val),
        'X_test': torch.from_numpy(X_test_tensor),
        'y_test': torch.from_numpy(y_test) if y_test is not None else None,
        'scaler': scaler,
        'feature_names': feature_cols,
        'n_features': n_features,
        'rul_cap': rul_cap,
        'window': window,
        'test_engine_ids': test_engine_ids_unique,
        'test_rul_true': test_rul_true,
    }
    return data


# ============================================================================
# 快速测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("数据加载器自检")
    print("=" * 60)

    # 测试 CWRU
    print("\n>>> 测试 CWRU 数据加载...")
    try:
        cwru = load_cwru_data()
        print(f"  X_train shape: {cwru['X_train'].shape}")
        print(f"  类别: {cwru['class_names']}")
    except Exception as e:
        print(f"  [ERR] {e}")

    # 测试 C-MAPSS
    print("\n>>> 测试 C-MAPSS 数据加载...")
    try:
        cmapss = load_cmapss_data()
        print(f"  X_train shape: {cmapss['X_train'].shape}")
        print(f"  X_test shape: {cmapss['X_test'].shape}")
        print(f"  y_test available: {cmapss['y_test'] is not None}")
    except Exception as e:
        print(f"  [ERR] {e}")

    print("\n[OK] 数据加载器自检完成")
