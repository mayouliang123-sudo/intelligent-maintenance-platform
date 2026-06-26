# 工业设备智能运维平台

## Intelligent Maintenance Platform for Industrial Equipment

基于深度学习的设备故障诊断与剩余寿命预测系统。

### 项目简介

本平台是自动化专业人工智能课程大作业，实现了两个工业智能运维核心任务的完整流程：

1. **滚动轴承故障诊断** — 基于 1D-CNN 对 CWRU 轴承振动信号进行四分类（正常/内圈故障/滚动体故障/外圈故障）
2. **航空发动机寿命预测** — 基于 CNN-LSTM 混合模型对 NASA C-MAPSS 发动机进行剩余使用寿命（RUL）预测

### 技术栈

| 组件 | 技术 |
|------|------|
| 深度学习框架 | PyTorch 2.6+ (CUDA) |
| Web 界面 | Streamlit |
| 模型架构1 | 1D-CNN（4层卷积，~200K参数） |
| 模型架构2 | CNN-LSTM（CNN特征提取 + 双向LSTM时序建模，~800K参数） |
| 专家系统 | 规则推理引擎（完全离线） |
| 数据来源 | CWRU 轴承数据中心 + NASA C-MAPSS |
| 可视化 | Matplotlib + Seaborn |

### 硬件要求

| 项目 | 最低要求 | 推荐配置 |
|------|---------|---------|
| CPU | Intel i5 / AMD R5 | Intel i7 / AMD R7 |
| 内存 | 8 GB | 16 GB |
| GPU | 无（可用CPU训练） | NVIDIA RTX 4060+ (8GB VRAM) |
| 硬盘 | 500 MB 空闲 | 1 GB 空闲 |

### 快速开始

#### 方式一：一键启动（推荐）

双击 `run.bat`，启动器会自动：
1. 检查 Python 版本
2. 安装缺失的依赖
3. 配置 Streamlit
4. 打开浏览器进入平台

#### 方式二：命令行启动

```bash
# 1. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 启动平台
python launcher.py
```

#### 方式三：直接启动 Streamlit

```bash
pip install -r requirements.txt
streamlit run app.py
```

### 项目结构

```
自动化人工智能大作业/
├── app.py                      # Streamlit 主应用（5页面）
├── launcher.py                 # 启动器（环境检查+自动安装+启动）
├── run.bat                     # Windows 一键启动脚本
├── requirements.txt            # Python 依赖清单
├── README.md                   # 本文档
│
├── data/                       # 数据模块
│   ├── config.py               # 数据集配置与超参数
│   ├── data_loader.py          # 统一数据加载与预处理
│   ├── download_data.py        # 数据集下载脚本
│   ├── cwru/                   # CWRU 轴承振动数据（.mat）
│   └── cmapss/                 # NASA C-MAPSS 发动机数据（.txt）
│
├── models/                     # 模型模块
│   ├── cwru_cnn.py             # 1D-CNN 轴承故障分类模型定义
│   ├── cmapss_lstm.py          # CNN-LSTM 发动机RUL预测模型定义
│   ├── train_cwru.py           # CWRU 模型训练脚本
│   └── train_cmapss.py         # C-MAPSS 模型训练脚本
│
└── llm/                        # 专家系统模块
    ├── expert_system.py        # 故障诊断 + 发动机退化知识库
    └── report_generator.py     # 结构化诊断报告生成器
```

### 功能页面

| 页面 | 功能 | 说明 |
|------|------|------|
| 首页 | 项目总览 | 三大子系统卡片、数据集统计、技术栈展示 |
| 轴承故障诊断 | 信号分析+分类 | 选择测试样本 -> 1D-CNN预测 -> 波形图+置信度柱状图 -> 诊断报告 |
| 发动机寿命预测 | RUL预测 | 选择发动机 -> CNN-LSTM预测 -> RUL仪表盘+传感器趋势 -> 维修建议 |
| 模型训练 | 在线训练 | 配置超参数 -> 子进程训练 -> 实时日志流 -> 训练曲线 |
| 智能报告 | 专家分析 | 故障机理/根因推理/维护建议 + AI知识问答 |

### 数据集说明

#### CWRU 轴承数据集
- **来源**: 凯斯西储大学轴承数据中心 (Case Western Reserve University)
- **内容**: 驱动端加速度计 12kHz 采样振动信号
- **类别**: 正常 / 内圈故障 / 滚动体故障 / 外圈故障（各含3种损伤直径）
- **样本数**: ~2,605 个分段（1024点/段，50%重叠）
- **引用**: https://engineering.case.edu/bearingdatacenter

#### NASA C-MAPSS 数据集
- **来源**: NASA Prognostics Center of Excellence
- **内容**: 涡扇发动机退化仿真数据（FD001 子集）
- **引擎数**: 100台训练 + 100台测试
- **特征**: 17个（3工况设置 + 14传感器）
- **时间窗**: 30 循环，RUL 封顶 125 循环
- **引用**: Saxena, A., et al. "Damage propagation modeling for aircraft engine run-to-failure simulation." PHM 2008.

### 模型性能

| 任务 | 指标 | 目标值 |
|------|------|--------|
| CWRU 轴承分类 | 准确率 | >= 92% |
| CWRU 轴承分类 | 宏平均 F1 | >= 0.88 |
| C-MAPSS RUL | RMSE | <= 18 循环 |
| C-MAPSS RUL | MAE | <= 14 循环 |

### 常见问题

**Q: 启动时提示 "Streamlit 未安装"？**
A: 运行 `pip install streamlit` 或使用 `python launcher.py` 自动安装。

**Q: CUDA 不可用，训练很慢？**
A: 确认已安装 NVIDIA 显卡驱动。然后安装 CUDA 版 PyTorch：
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**Q: 数据集下载失败？**
A: 可能是 GitHub 连接问题。数据下载脚本内置了多镜像切换和重试机制。也可以手动下载：
- CWRU: https://engineering.case.edu/bearingdatacenter/download-data-file
- C-MAPSS: https://data.nasa.gov/

**Q: 如何重置模型？**
A: 删除 `models/cwru_cnn_best.pth` 和 `models/cmapss_lstm_best.pth`，然后在「模型训练」页面重新训练。

### 许可

本项目仅用于教育学习目的。数据集版权归原作者所有。

---

*自动化专业 人工智能大作业*
*2026*
