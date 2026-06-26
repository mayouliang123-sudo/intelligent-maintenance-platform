# -*- coding: utf-8 -*-
"""
数据集配置模块

定义两个真实公开数据集的下载地址、文件到故障类别的映射、以及信号处理参数。
- CWRU: 凯斯西储大学轴承振动数据集（故障诊断，分类任务）
- C-MAPSS: NASA 涡轮风扇发动机退化数据集（剩余寿命预测，回归任务）

严禁使用模拟数据，所有数据均从公开来源真实下载。
"""

import os

# 当前文件所在目录（data/）
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CWRU_DIR = os.path.join(DATA_DIR, "cwru")
CMAPSS_DIR = os.path.join(DATA_DIR, "cmapss")

# ----------------------------------------------------------------------------
# CWRU 轴承数据集（驱动端 12kHz 采样）
# 来源：凯斯西储大学轴承数据中心
#   https://engineering.case.edu/bearingdatacenter
# 每个 .mat 文件是一种工况下的振动信号，按编号映射到 4 大故障类别。
# ----------------------------------------------------------------------------
CWRU_BASE_URL = "https://engineering.case.edu/sites/default/files"

# 4 个故障类别（自动化故障诊断标准分类）
FAULT_CLASSES = ["正常", "内圈故障", "滚动体故障", "外圈故障"]
FAULT_CLASS_TO_IDX = {name: i for i, name in enumerate(FAULT_CLASSES)}

# 文件编号 -> 故障类别（每类多个不同故障尺寸的文件，增加样本多样性）
# 97  : 正常基线
# 105/118/130 : 内圈故障（0.007/0.014/0.021 英寸）
# 169/185/197 : 滚动体故障（0.007/0.014/0.021 英寸）
# 209/222/234 : 外圈故障（0.007/0.014/0.021 英寸，6 点钟方向）
CWRU_FILES = {
    "97":  "正常",
    "105": "内圈故障",
    "118": "内圈故障",
    "130": "内圈故障",
    "169": "滚动体故障",
    "185": "滚动体故障",
    "197": "滚动体故障",
    "209": "外圈故障",
    "222": "外圈故障",
    "234": "外圈故障",
}

# ----------------------------------------------------------------------------
# NASA C-MAPSS 涡轮风扇发动机数据集
# 来源：NASA Prognostics Center of Excellence
# 通过 GitHub 公开镜像下载，主源失败时自动切换备用镜像。
#
# FD001: 单工况 (海平面)，100 训练 / 100 测试
# FD002: 6 工况变化，       260 训练 / 259 测试 ← 真正的挑战
# ----------------------------------------------------------------------------
CMAPSS_FILES = [
    "train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt",
    "train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt",
]

# 主镜像 + 备用镜像（按顺序尝试）
CMAPSS_MIRRORS = [
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData",
    "https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/CMAPSSData",
]

# C-MAPSS 原始列名：1 引擎号 + 1 周期 + 3 工况设置 + 21 传感器
CMAPSS_COLUMNS = (
    ["engine_id", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# FD001: 14 个有效传感器（去除恒定/无信息传感器）
CMAPSS_USEFUL_SENSORS_FD001 = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]

# FD002: 多工况下所有传感器都可能变化，保留更多传感器 + 工况设置
# 多工况时 op_settings 不再恒定，必须作为特征输入
CMAPSS_USEFUL_SENSORS_FD002 = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]

# 向后兼容别名
CMAPSS_USEFUL_SENSORS = CMAPSS_USEFUL_SENSORS_FD001

# ---- 各数据集独立参数 ----
CMAPSS_DATASETS = {
    "FD001": {
        "train_engines": 100,
        "test_engines": 100,
        "conditions": 1,
        "description": "单工况 (海平面恒定)",
        "useful_sensors": CMAPSS_USEFUL_SENSORS_FD001,
        "window": 30,
        "rul_cap": 125,
    },
    "FD002": {
        "train_engines": 260,
        "test_engines": 259,
        "conditions": 6,
        "description": "6种工况变化 (高度/马赫数/温度切换)",
        "useful_sensors": CMAPSS_USEFUL_SENSORS_FD002,
        "window": 30,
        "rul_cap": 125,
    },
}

# ----------------------------------------------------------------------------
# 信号处理 / 训练超参
# ----------------------------------------------------------------------------
# CWRU：每段切片长度（点数），相邻切片步长（重叠采样以扩充样本）
CWRU_SEGMENT_LEN = 1024
CWRU_SEGMENT_STEP = 512

# C-MAPSS：滑动时间窗长度，RUL 标签封顶值（分段线性退化模型，业界惯例 125）
CMAPSS_WINDOW = 30
CMAPSS_RUL_CAP = 125
