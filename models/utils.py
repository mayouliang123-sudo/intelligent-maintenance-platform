# -*- coding: utf-8 -*-
"""
共享工具函数

消除 train_cwru.py 和 train_cmapss.py 之间的重复代码。
"""

import numpy as np
import torch


def set_seed(seed=42):
    """固定随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred="cpu"):
    """获取计算设备"""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
