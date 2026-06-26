# -*- coding: utf-8 -*-
"""
NASA C-MAPSS 发动机剩余寿命预测模型 — CNN-LSTM 混合架构

输入: (batch, 30, 17) — 30个时间步 × 17个传感器特征
输出: (batch, 1) — 预测的剩余使用寿命 (RUL)

架构设计理念：
- 1D 卷积层在时间维度上提取多传感器间的交互特征
- 双向 LSTM 捕获退化趋势的时间依赖（正向+反向）
- CNN 前置减少了 LSTM 需要处理的维度，加速训练
- 最后时间步 + 全局平均池化拼接，同时保留局部和全局信息
"""

import torch
import torch.nn as nn


class CMAPSS_CNN_LSTM(nn.Module):
    """
    CNN-LSTM 混合 RUL 预测模型

    Parameters
    ----------
    n_features : int
        输入特征数（默认 17 = 3 工况 + 14 传感器）
    window : int
        时间窗长度（默认 30）
    lstm_hidden : int
        LSTM 隐藏层维度
    lstm_layers : int
        LSTM 层数
    dropout : float
        Dropout 比率
    """

    def __init__(self, n_features=17, window=30, lstm_hidden=128,
                 lstm_layers=2, dropout=0.3):
        super(CMAPSS_CNN_LSTM, self).__init__()
        self.window = window
        self.n_features = n_features

        # ---- 时序卷积特征提取 ----
        # 输入 (batch, n_features, window)，对每个时间步做跨传感器卷积
        self.conv_block = nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )  # 输出: (batch, 64, window) -> 转置为 (batch, window, 64)

        # ---- 双向 LSTM ----
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )  # 输出: (batch, window, lstm_hidden * 2)

        lstm_output_dim = lstm_hidden * 2  # 双向

        # ---- 回归头 ----
        self.regressor = nn.Sequential(
            nn.Linear(lstm_output_dim * 2, 256),  # last_step + global_avg
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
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

        # LSTM 正交初始化
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
                n = param.size(0)
                # forget gate bias 设为 1（推荐做法）
                param.data[n // 4: n // 2].fill_(1)

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor (batch, window, n_features)

        Returns
        -------
        Tensor (batch, 1) — 预测的 RUL 值（非负）
        """
        batch_size = x.size(0)

        # CNN: (batch, window, features) -> (batch, features, window)
        x_cnn = x.permute(0, 2, 1)
        x_cnn = self.conv_block(x_cnn)                      # (batch, 64, window)
        x_cnn = x_cnn.permute(0, 2, 1)                      # (batch, window, 64)

        # LSTM
        lstm_out, _ = self.lstm(x_cnn)                      # (batch, window, lstm_hidden*2)

        # 特征融合：最后时间步 + 全局平均池化
        last_step = lstm_out[:, -1, :]                       # (batch, lstm_hidden*2)
        global_avg = lstm_out.mean(dim=1)                     # (batch, lstm_hidden*2)
        combined = torch.cat([last_step, global_avg], dim=1) # (batch, lstm_hidden*4)

        # 回归
        rul_pred = self.regressor(combined)                   # (batch, 1)

        # 确保 RUL 合理范围内（非负，不超过训练标签封顶值的 1.2 倍）
        return torch.clamp(rul_pred, min=0, max=150)

    def predict(self, x):
        """推理接口"""
        self.eval()
        with torch.no_grad():
            return self.forward(x).squeeze(-1)  # (batch,)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = CMAPSS_CNN_LSTM()
    total, trainable = count_parameters(model)
    print(f"CMAPSS_CNN_LSTM 参数量: {total:,} (可训练: {trainable:,})")

    # 测试前向传播
    x = torch.randn(4, 30, 17)
    pred = model(x)
    print(f"输入: {x.shape} -> RUL预测: {pred.squeeze().tolist()}")
