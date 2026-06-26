# -*- coding: utf-8 -*-
"""
CWRU 轴承故障诊断模型 — 1D-CNN

针对 12kHz 驱动端振动信号的四分类深度学习模型。
输入: (batch, 1, 1024) — 单通道振动信号片段
输出: (batch, 4) — 正常/内圈故障/滚动体故障/外圈故障 的 Softmax 概率

架构设计理念：
- 第一层大卷积核(64)捕获轴承故障特征频率的低频分量
- 逐层缩小卷积核，从宏观到微观提取多尺度特征
- BatchNorm 稳定小批量训练，Dropout 防止过拟合
- AdaptiveAvgPool 使网络适配不同输入长度
"""

import torch
import torch.nn as nn


class CWRU_CNN(nn.Module):
    """
    1D-CNN 轴承故障分类器

    Parameters
    ----------
    in_channels : int
        输入通道数（默认 1，即 DE 振动信号）
    num_classes : int
        分类数（默认 4）
    dropout : float
        Dropout 比率
    """

    def __init__(self, in_channels=1, num_classes=4, dropout=0.4):
        super(CWRU_CNN, self).__init__()

        # ---- 卷积特征提取器 ----
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=64, stride=2, padding=32),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )  # 输出: (16, 128)  [1024 -> /2 /2 -> 256 -> /2 -> 128]

        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=32, stride=1, padding=16),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )  # 输出: (32, 64)

        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=16, stride=1, padding=8),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )  # 输出: (64, 32)

        self.conv4 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
        )  # 输出: (128, 4)

        # ---- 分类器 ----
        self.classifier = nn.Sequential(
            nn.Flatten(),                # 128 * 4 = 512
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.75),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        """Kaiming 初始化，适配 ReLU 激活"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor (batch, 1, signal_length)

        Returns
        -------
        Tensor (batch, num_classes) — 未归一化的 logits
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return self.classifier(x)

    def predict(self, x):
        """
        推理接口，返回预测类别和置信度。

        Returns
        -------
        pred_class : Tensor (batch,) — 预测类别索引
        confidence : Tensor (batch,) — 最大 Softmax 概率
        probs : Tensor (batch, num_classes) — 各类别概率
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            confidence, pred_class = torch.max(probs, dim=1)
        return pred_class, confidence, probs


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = CWRU_CNN()
    total, trainable = count_parameters(model)
    print(f"CWRU_CNN 参数量: {total:,} (可训练: {trainable:,})")

    # 测试前向传播
    x = torch.randn(4, 1, 1024)
    logits = model(x)
    print(f"输入: {x.shape} -> 输出: {logits.shape}")
    pred, conf, probs = model.predict(x)
    print(f"预测类别: {pred}, 置信度: {conf}")
