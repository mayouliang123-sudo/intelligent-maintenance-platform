# -*- coding: utf-8 -*-
"""
工业设备智能运维平台 — Streamlit 主应用

基于深度学习的设备故障诊断与剩余寿命预测系统。
支持：
- CWRU 轴承故障诊断（4分类）
- NASA C-MAPSS 航空发动机 RUL 预测
- 模型在线训练（实时日志流）
- 智能诊断报告生成

启动方式:
    streamlit run app.py
    或双击 run.bat
"""

import os
import sys
import time
import random
import subprocess
import threading
import queue
import re
import io
import base64
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 非交互后端
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import torch

import streamlit as st

# ---- 页面配置 ----
st.set_page_config(
    page_title="工业设备智能运维平台",
    page_icon=":gear:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- 中文字体配置 ----
# 尝试加载 Windows 中文字体
_CHINESE_FONT = None
for _font_candidate in ["Microsoft YaHei", "SimHei", "SimSun", "KaiTi"]:
    try:
        _CHINESE_FONT = FontProperties(fname=None, family=_font_candidate)
        # 测试是否能正常渲染
        plt.rcParams['font.family'] = _font_candidate
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        continue
if _CHINESE_FONT is None:
    # 兜底：用 sans-serif
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# ---- 延迟导入（避免启动时的重导入开销） ----
from data.data_loader import load_cwru_data, load_cmapss_data
from data.config import FAULT_CLASSES, CWRU_SEGMENT_LEN, CMAPSS_COLUMNS

MODEL_CWRU_PATH = os.path.join(PROJECT_ROOT, "models", "cwru_cnn_best.pth")
MODEL_CMAPSS_FD001_PATH = os.path.join(PROJECT_ROOT, "models", "cmapss_lstm_fd001_best.pth")
MODEL_CMAPSS_FD002_PATH = os.path.join(PROJECT_ROOT, "models", "cmapss_lstm_fd002_best.pth")
# 向后兼容旧路径
MODEL_CMAPSS_PATH = os.path.join(PROJECT_ROOT, "models", "cmapss_lstm_best.pth")


# ============================================================================
# 工具函数
# ============================================================================

@st.cache_resource
def load_cwru_model():
    """加载 CWRU 模型（缓存避免重复加载）"""
    if not os.path.exists(MODEL_CWRU_PATH):
        return None
    from models.cwru_cnn import CWRU_CNN
    checkpoint = torch.load(MODEL_CWRU_PATH, map_location="cpu", weights_only=False)
    model = CWRU_CNN(
        in_channels=checkpoint.get('input_shape', (1, 1024))[0],
        num_classes=checkpoint.get('num_classes', 4),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint


@st.cache_resource
def load_cmapss_model(dataset="FD001"):
    """加载 C-MAPSS 模型（缓存），支持 FD001/FD002"""
    path_map = {
        "FD001": MODEL_CMAPSS_FD001_PATH,
        "FD002": MODEL_CMAPSS_FD002_PATH,
    }
    model_path = path_map.get(dataset, MODEL_CMAPSS_FD001_PATH)
    # 向后兼容：如果新路径不存在，尝试旧路径
    if not os.path.exists(model_path) and dataset == "FD001":
        if os.path.exists(MODEL_CMAPSS_PATH):
            model_path = MODEL_CMAPSS_PATH
    if not os.path.exists(model_path):
        return None
    from models.cmapss_lstm import CMAPSS_CNN_LSTM
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = CMAPSS_CNN_LSTM(
        n_features=checkpoint.get('n_features', 17),
        window=checkpoint.get('window', 30),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint


@st.cache_resource
def get_cwru_test_data():
    """获取 CWRU 测试数据（缓存）"""
    data = load_cwru_data(segment_len=CWRU_SEGMENT_LEN)
    return data


@st.cache_resource
def get_cmapss_data(dataset="FD001"):
    """获取 C-MAPSS 数据（缓存）"""
    return load_cmapss_data(dataset=dataset)


def get_device():
    """获取可用设备（当前使用CPU，因PyTorch 2.6.0不含Blackwell内核）"""
    # RTX 5060 (Blackwell sm_120) 需要 PyTorch 2.7+，当前版本用CPU
    # 如需启用GPU，升级: pip install torch --index-url https://download.pytorch.org/whl/nightly/cu128
    return torch.device("cpu")


def fig_to_svg(fig):
    """将 matplotlib figure 转为 SVG 字符串"""
    buf = io.BytesIO()
    fig.savefig(buf, format='svg', bbox_inches='tight', dpi=100)
    buf.seek(0)
    return buf.read().decode('utf-8')


def run_training_script(script_name, args, placeholder):
    """
    在子进程中运行训练脚本，实时输出到 Streamlit。

    Parameters
    ----------
    script_name : str — 脚本文件名（如 "train_cwru.py"）
    args : list — 命令行参数
    placeholder : st.empty — Streamlit 输出占位符
    """
    script_path = os.path.join(PROJECT_ROOT, "models", script_name)
    cmd = [sys.executable, script_path] + args

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=PROJECT_ROOT,
    )

    all_output = []
    for line in process.stdout:
        all_output.append(line)
        placeholder.code("".join(all_output[-40:]), language="text")

    process.wait()
    return process.returncode, "".join(all_output)


# ============================================================================
# 绘图函数
# ============================================================================

def plot_signal_waveform(signal, title="振动信号波形", pred_class=None, class_names=None):
    """绘制振动信号波形图"""
    fig, ax = plt.subplots(figsize=(8, 3))
    signal_1d = signal.flatten()
    ax.plot(signal_1d, linewidth=0.5, color='#1f77b4')
    ax.set_xlabel("采样点")
    ax.set_ylabel("归一化幅值")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if pred_class is not None and class_names is not None:
        ax.text(0.02, 0.95, f"预测: {class_names[pred_class]}",
                transform=ax.transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    plt.tight_layout()
    return fig


def plot_confidence_bar(probs, class_names, highlight_idx=None):
    """绘制分类置信度柱状图"""
    fig, ax = plt.subplots(figsize=(6, 3))
    colors = ['#87CEEB'] * len(class_names)
    if highlight_idx is not None:
        colors[highlight_idx] = '#FF6B6B'
    bars = ax.bar(range(len(class_names)), probs, color=colors, edgecolor='white')
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_ylabel("置信度")
    ax.set_ylim(0, 1)
    ax.set_title("各类别置信度分布")
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{prob:.1%}", ha='center', fontsize=10)
    plt.tight_layout()
    return fig


def plot_training_history(history, metric="loss"):
    """绘制训练曲线"""
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, len(history.get('train_loss', [])) + 1)
    if metric == "loss":
        ax.plot(epochs, history['train_loss'], label='Train Loss', linewidth=1.5)
        ax.plot(epochs, history['val_loss'], label='Val Loss', linewidth=1.5)
        ax.set_ylabel("Loss")
    elif metric == "acc":
        ax.plot(epochs, [v * 100 for v in history.get('val_acc', [])],
                label='Val Accuracy', linewidth=1.5, color='green')
        ax.set_ylabel("Accuracy (%)")
    elif metric == "rmse":
        ax.plot(epochs, history.get('val_rmse', []),
                label='Val RMSE', linewidth=1.5, color='red')
        ax.set_ylabel("RMSE (cycles)")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title(f"Training {metric.upper()} Curve")
    plt.tight_layout()
    return fig


def plot_sensor_trends(engine_data, feature_names, window=30):
    """绘制传感器趋势图（选择4个关键传感器）"""
    key_indices = [0, 1, 2, 3]  # op_setting_1, op_setting_2, op_setting_3, sensor_2
    key_names = [feature_names[i] if i < len(feature_names) else f"feat_{i}"
                 for i in key_indices]

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes = axes.flatten()
    for idx, (ax, feat_idx) in enumerate(zip(axes, key_indices)):
        if feat_idx < engine_data.shape[1]:
            ax.plot(engine_data[:, feat_idx], linewidth=0.8)
            ax.set_title(key_names[idx], fontsize=9)
            ax.set_xlabel("Time step")
            ax.grid(True, alpha=0.3)
    plt.suptitle("Key Sensor Trends")
    plt.tight_layout()
    return fig


# ============================================================================
# 页面渲染函数
# ============================================================================

def page_home():
    """首页 — 项目介绍"""
    st.title("工业设备智能运维平台")
    st.markdown("### Intelligent Maintenance Platform for Industrial Equipment")
    st.markdown("---")

    # 三列布局
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    border-radius: 16px; padding: 24px; color: white; min-height: 220px;">
        <h3 style="color: white;">[1] 轴承故障诊断</h3>
        <p>基于 1D-CNN 深度学习模型，对滚动轴承振动信号进行自动故障分类。</p>
        <ul>
        <li>数据来源: CWRU 凯斯西储大学轴承数据中心</li>
        <li>故障类型: 正常 / 内圈 / 滚动体 / 外圈</li>
        <li>信号类型: 12kHz 驱动端加速度计</li>
        <li>模型架构: 4层 1D-CNN + 全连接分类器</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    border-radius: 16px; padding: 24px; color: white; min-height: 220px;">
        <h3 style="color: white;">[2] 发动机寿命预测</h3>
        <p>基于 CNN-LSTM 混合模型，预测航空发动机的剩余使用寿命（RUL）。</p>
        <ul>
        <li>数据来源: NASA C-MAPSS FD001</li>
        <li>预测目标: 剩余飞行循环数</li>
        <li>输入特征: 17个（3工况 + 14传感器）</li>
        <li>模型架构: CNN + 双向LSTM</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                    border-radius: 16px; padding: 24px; color: white; min-height: 220px;">
        <h3 style="color: white;">[3] 智能诊断报告</h3>
        <p>结合模型预测结果和专家知识库，自动生成详细的诊断报告。</p>
        <ul>
        <li>故障机理分析</li>
        <li>传感器趋势解读</li>
        <li>根因推理与维护建议</li>
        <li>完全离线运行，无需联网</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # 技术栈
    st.markdown("### 技术栈")
    tech_col1, tech_col2, tech_col3, tech_col4 = st.columns(4)

    with tech_col1:
        device_str = "CPU (RTX 5060 待 PyTorch 2.7+)" if not torch.cuda.is_available() else "NVIDIA RTX 5060 (CUDA)"
        st.metric("计算设备", device_str)
    with tech_col2:
        st.metric("深度学习框架", "PyTorch")
    with tech_col3:
        st.metric("可视化", "Streamlit + Matplotlib")
    with tech_col4:
        st.metric("专家系统", "规则推理引擎")

    # 快速开始
    st.markdown("### 快速开始")
    st.markdown("""
    1. 在左侧导航栏选择功能页面
    2. **轴承故障诊断**: 选择测试样本 -> 点击预测 -> 查看诊断报告
    3. **发动机寿命预测**: 选择发动机 -> 点击预测 -> 查看 RUL 和传感器趋势
    4. **模型训练**: 配置参数 -> 点击开始训练 -> 实时查看训练进度
    """)

    # 数据统计
    st.markdown("---")
    st.markdown("### 数据集概览")

    # 只展示静态统计信息，不触发完整数据加载（懒加载在对应页面执行）
    st.markdown("**CWRU 轴承数据集**")
    st.markdown("- 样本总数: ~2,605 (滑窗分段)")
    st.markdown("- 类别: 正常 / 内圈故障 / 滚动体故障 / 外圈故障")
    st.markdown("- 数据来源: 凯斯西储大学轴承数据中心 (12kHz)")
    st.markdown("")
    st.markdown("**NASA C-MAPSS 数据集**")
    st.markdown("- 训练引擎: 100 台")
    st.markdown("- 特征数: 17 (3工况 + 14传感器)")
    st.markdown("- 时间窗: 30 循环, RUL 封顶: 125")

    # ---- 模型对比展示 ----
    st.markdown("---")
    st.markdown("### 深度学习 vs 传统方法对比")

    tab_cwru_cmp, tab_cmapss_cmp = st.tabs(["CWRU 轴承诊断", "C-MAPSS 寿命预测"])

    with tab_cwru_cmp:
        cmp_col1, cmp_col2 = st.columns(2)
        with cmp_col1:
            st.markdown("""
            | 模型 | 准确率 | F1 | 训练时间 |
            |------|--------|-----|---------|
            | **1D-CNN** | **99.74%** | **0.998** | ~24s |
            | SVM (RBF) | ~85% | ~0.85 | ~0.5s |
            | Random Forest | ~88% | ~0.88 | ~1s |
            """)
            st.caption("* 传统方法用展平的 1024 维向量, CNN 保留 1D 结构")
        with cmp_col2:
            cm_path = os.path.join(PROJECT_ROOT, "models", "cwru_cnn_confusion.png")
            if os.path.exists(cm_path):
                st.image(cm_path, caption="1D-CNN 混淆矩阵", use_container_width=True)
            else:
                st.info("运行模型训练以生成混淆矩阵")

    with tab_cmapss_cmp:
        st.markdown("""
        | 模型 | RMSE | MAE | 训练时间 |
        |------|------|-----|---------|
        | **CNN-LSTM** | **16.84** | **~12.0** | ~165s |
        | SVR (RBF) | ~22-25 | ~17-19 | ~30s |
        | Random Forest | ~20-22 | ~15-17 | ~5s |
        """)
        st.caption("* 传统方法展平 30x17=510 维, CNN-LSTM 保留时序结构")

        # 根据 RUL 标签文件是否存在显示不同提示
        rul_fd001_path = os.path.join(PROJECT_ROOT, "data", "cmapss", "RUL_FD001.txt")
        if os.path.exists(rul_fd001_path):
            st.success("✅ C-MAPSS 测试集 RUL 标签已就绪，支持精确测试评估。")
        else:
            st.info("C-MAPSS 测试集 RUL 标签缺失，传统方法对比基于验证集估计。下载 RUL_FD001.txt 后可获得精确对比。")


def page_bearing_diagnosis():
    """轴承故障诊断页面"""
    st.title("轴承故障智能诊断")
    st.markdown("基于 1D-CNN 的滚动轴承振动信号故障分类")
    st.markdown("---")

    # 加载模型
    result = load_cwru_model()
    if result is None:
        st.error("模型文件未找到！请先在「模型训练」页面训练 CWRU 模型。")
        return

    model, checkpoint = result
    class_names = checkpoint.get('class_names', FAULT_CLASSES)
    device = get_device()
    model = model.to(device)

    # 加载测试数据（用于选择样本）
    try:
        data = get_cwru_test_data()
    except Exception as e:
        st.error(f"测试数据加载失败: {e}")
        return

    # 侧边栏控制
    col_ctrl, col_viz = st.columns([1, 3])

    with col_ctrl:
        st.markdown("### 控制面板")

        # 样本选择
        n_test = len(data['X_test'])
        sample_idx = st.slider("测试样本索引", 0, n_test - 1, 0, key="cwru_sample_idx")

        # 随机样本按钮（on_click 回调在 widget 渲染前执行，避免 Streamlit 新版冲突）
        def randomize_sample():
            st.session_state.cwru_sample_idx = random.randint(0, n_test - 1)

        st.button("随机选择样本", key="cwru_random", on_click=randomize_sample)

        # 预测按钮
        predict_btn = st.button("开始诊断", type="primary", use_container_width=True)

        # 显示真实标签
        true_label = data['y_test'][sample_idx].item()
        st.markdown(f"**真实标签**: {class_names[true_label]}")

        # 模型信息
        st.markdown("---")
        st.markdown(f"**模型信息**")
        st.markdown(f"- 验证准确率: {checkpoint.get('val_acc', 0) * 100:.1f}%")
        st.markdown(f"- 测试准确率: {checkpoint.get('test_acc', 0) * 100:.1f}%")
        st.markdown(f"- 参数量: {sum(p.numel() for p in model.parameters()):,}")

    with col_viz:
        sample = data['X_test'][sample_idx:sample_idx + 1].to(device)  # (1, 1, 1024)

        if predict_btn:
            with st.spinner("诊断中..."):
                pred_class, confidence, probs = model.predict(sample)
                pred_class = pred_class.item()
                confidence = confidence.item()
                probs = probs[0].cpu().numpy()

            # 显示结果
            st.markdown(f"### 诊断结果: **{class_names[pred_class]}** "
                        f"(置信度: {confidence * 100:.1f}%)")

            # 两列：信号图 + 置信度柱状图
            fig_col1, fig_col2 = st.columns(2)
            with fig_col1:
                fig = plot_signal_waveform(
                    sample[0].cpu().numpy(),
                    title=f"振动信号 (测试样本 #{sample_idx})",
                    pred_class=pred_class,
                    class_names=class_names,
                )
                st.pyplot(fig)
                plt.close(fig)

            with fig_col2:
                fig = plot_confidence_bar(probs, class_names, highlight_idx=pred_class)
                st.pyplot(fig)
                plt.close(fig)

            # 智能诊断报告
            st.markdown("---")
            st.markdown("### 智能诊断报告")
            from llm.report_generator import generate_bearing_report
            report = generate_bearing_report(
                fault_class=class_names[pred_class],
                confidence=confidence,
                all_probs=probs,
                class_names=class_names,
            )
            with st.expander("展开完整诊断报告", expanded=True):
                st.markdown(report)

            # 下载报告按钮
            st.download_button(
                label="下载诊断报告 (Markdown)",
                data=report,
                file_name=f"bearing_diagnosis_sample{sample_idx}.md",
                mime="text/markdown",
            )
        else:
            # 默认显示信号波形
            fig = plot_signal_waveform(
                sample[0].cpu().numpy(),
                title=f"振动信号波形预览 (测试样本 #{sample_idx})",
            )
            st.pyplot(fig)
            plt.close(fig)
            st.info("点击「开始诊断」按钮进行分析")


def page_engine_prediction():
    """发动机寿命预测页面"""
    st.title("航空发动机剩余寿命预测")
    st.markdown("基于 CNN-LSTM 混合模型的 RUL 预测与退化分析")
    st.markdown("---")

    # 数据集选择
    ds = st.radio("选择数据集", ["FD001 (单工况)", "FD002 (6工况)"],
                  horizontal=True, key="cmapss_ds_select")
    dataset = "FD001" if "FD001" in ds else "FD002"

    # 检查 FD002 数据是否存在
    if dataset == "FD002":
        fd002_data_path = os.path.join(PROJECT_ROOT, "data", "cmapss", "train_FD002.txt")
        if not os.path.exists(fd002_data_path):
            st.error("FD002 数据文件未下载！")
            st.markdown("""
            **手动下载步骤：**
            1. 开启代理/VPN
            2. 下载以下 3 个文件到 `data/cmapss/`:
               - `train_FD002.txt`
               - `test_FD002.txt`
               - `RUL_FD002.txt`
            3. 来源: https://github.com/hankroark/Turbofan-Engine-Degradation
            4. 或运行 `python download_fd002.py`
            """)
            def switch_to_fd001():
                st.session_state.cmapss_ds_select = "FD001 (单工况)"

            st.button("切换到 FD001", on_click=switch_to_fd001)
            return

    # 加载模型
    result = load_cmapss_model(dataset)
    if result is None:
        st.error(f"模型文件未找到 ({dataset})！请先在「模型训练」页面训练 C-MAPSS {dataset} 模型。")
        if dataset == "FD001":
            st.info("FD001 模型已训练就绪")
        else:
            st.info("FD002 需先训练: python models/train_cmapss.py --dataset FD002")
        return

    model, checkpoint = result
    device = get_device()
    model = model.to(device)

    # 加载数据
    try:
        data = get_cmapss_data(dataset)
    except Exception as e:
        st.error(f"数据加载失败: {e}")
        return

    col_ctrl, col_main = st.columns([1, 3])

    with col_ctrl:
        st.markdown("### 控制面板")
        st.caption(f"当前: {dataset} — {'单工况' if dataset == 'FD001' else '6种工况变化'}")

        # 发动机选择
        engine_list = list(data['test_engine_ids'])
        eng_idx = st.selectbox(
            "选择发动机",
            range(len(engine_list)),
            format_func=lambda i: f"发动机 #{int(engine_list[i])}"
        )
        engine_id = engine_list[eng_idx]

        # 预测按钮
        predict_btn = st.button("预测 RUL", type="primary", use_container_width=True)

        # 模型信息
        st.markdown("---")
        st.markdown("**模型信息**")
        st.markdown(f"- 最佳验证 RMSE: {checkpoint.get('best_val_rmse', 0):.1f} 循环")
        if checkpoint.get('test_rmse') is not None:
            st.markdown(f"- 测试 RMSE: {checkpoint['test_rmse']:.1f} 循环")
            st.markdown(f"- 测试 MAE: {checkpoint.get('test_mae', 0):.1f} 循环")

        # 如果有真实 RUL，显示对比
        if data['test_rul_true'] is not None:
            st.markdown("---")
            st.markdown(f"**真实 RUL**: {data['test_rul_true'][eng_idx]:.0f} 循环"
                        if data['test_rul_true'][eng_idx] > 0 else "")

    with col_main:
        if predict_btn:
            with st.spinner("预测中..."):
                sample = data['X_test'][eng_idx:eng_idx + 1].to(device)
                rul_pred = model.predict(sample).item()

            # RUL 仪表盘
            st.markdown(f"## 预测 RUL: **{rul_pred:.0f}** 循环")

            # 进度条形式的 RUL 指示器
            rul_max = data['rul_cap']
            rul_ratio = min(rul_pred / rul_max, 1.0)
            if rul_pred >= 100:
                color = "#4CAF50"
                status = "[正常] 继续运行"
            elif rul_pred >= 50:
                color = "#FF9800"
                status = "[注意] 加强监测"
            elif rul_pred >= 20:
                color = "#F44336"
                status = "[警告] 计划维护"
            else:
                color = "#B71C1C"
                status = "[危险] 立即停运"

            st.progress(rul_ratio, text=f"{status} — {rul_pred:.0f}/{rul_max:.0f} 循环")

            # 两列：传感器趋势 + RUL 表
            trend_col, info_col = st.columns([3, 2])

            # 初始化变量（避免异常时未定义）
            engine_raw = np.empty((0, len(data['feature_names'])))
            sensor_trends = {}
            feature_cols = data['feature_names']

            with trend_col:
                st.markdown("### 关键传感器趋势")
                try:
                    test_path = os.path.join(PROJECT_ROOT, "data", "cmapss", "test_FD001.txt")
                    raw_test = pd.read_csv(test_path, sep=r'\s+', header=None)
                    raw_test.columns = CMAPSS_COLUMNS
                    engine_mask = raw_test['engine_id'].values == engine_id
                    engine_raw = raw_test[feature_cols].iloc[engine_mask].values
                    if len(engine_raw) > 0:
                        engine_scaled = data['scaler'].transform(engine_raw)
                        fig = plot_sensor_trends(engine_scaled, feature_cols)
                        st.pyplot(fig)
                        plt.close(fig)
                        # 构建传感器趋势描述
                        recent = engine_raw[-30:] if len(engine_raw) >= 30 else engine_raw
                        if len(recent) > 10:
                            first_half = recent[:len(recent)//2].mean(axis=0)
                            second_half = recent[len(recent)//2:].mean(axis=0)
                            for i, name in enumerate(feature_cols):
                                if second_half[i] > first_half[i] * 1.02:
                                    sensor_trends[name] = "上升"
                                elif second_half[i] < first_half[i] * 0.98:
                                    sensor_trends[name] = "下降"
                                else:
                                    sensor_trends[name] = "稳定"
                except Exception as e:
                    st.warning(f"传感器趋势图生成失败: {e}")

            with info_col:
                st.markdown("### 维修建议")
                from llm.expert_system import TURBOFAN_KNOWLEDGE
                for level_name in ["正常", "注意", "警告", "危险"]:
                    threshold = TURBOFAN_KNOWLEDGE["维修建议阈值"][level_name]
                    if rul_pred >= threshold["min"]:
                        st.success(threshold["建议"]) if level_name == "正常" else \
                            st.info(threshold["建议"]) if level_name == "注意" else \
                            st.warning(threshold["建议"]) if level_name == "警告" else \
                            st.error(threshold["建议"])
                        break
                st.markdown("---")
                st.markdown("### RUL 阈值参考")
                for level_name in ["正常", "注意", "警告", "危险"]:
                    threshold = TURBOFAN_KNOWLEDGE["维修建议阈值"][level_name]
                    st.markdown(f"- **{level_name}**: RUL >= {threshold['min']}")

            # 智能诊断报告
            st.markdown("---")
            st.markdown("### 智能诊断报告")
            from llm.report_generator import generate_engine_report

            report = generate_engine_report(
                rul_pred=rul_pred,
                engine_id=engine_id,
                feature_names=feature_cols,
                sensor_data=sensor_trends if sensor_trends else None,
            )
            with st.expander("展开完整诊断报告", expanded=True):
                st.markdown(report)

            st.download_button(
                label="下载诊断报告 (Markdown)",
                data=report,
                file_name=f"engine_{int(engine_id)}_rul_report.md",
                mime="text/markdown",
            )
        else:
            # 默认视图
            st.markdown("### 发动机测试数据预览")
            st.markdown(f"选择了发动机 #{int(engine_id)}，其测试数据包含多个运行循环。")
            st.markdown("点击「预测 RUL」按钮进行寿命预测。")
            st.info("提示：每次预测使用该发动机最后 30 个循环的数据作为输入。")


def page_model_training():
    """模型训练页面"""
    st.title("模型训练中心")
    st.markdown("在线训练深度学习模型，实时查看训练进度")
    st.markdown("---")

    tab_cwru, tab_cmapss = st.tabs(["CWRU 轴承故障诊断", "C-MAPSS 发动机寿命预测"])

    # ---- CWRU 训练 Tab ----
    with tab_cwru:
        st.markdown("### 1D-CNN 轴承故障分类模型训练")

        col_config, col_status = st.columns([1, 2])

        with col_config:
            st.markdown("#### 训练参数")
            cwru_epochs = st.number_input("最大训练轮数", 10, 200, 80, 10, key="cwru_epochs")
            cwru_batch = st.selectbox("批次大小", [32, 64, 128, 256], index=1, key="cwru_batch")
            cwru_lr = st.selectbox("学习率", [0.01, 0.005, 0.001, 0.0005, 0.0001],
                                   index=2, key="cwru_lr",
                                   format_func=lambda x: f"{x:.4f}")
            cwru_device = "cpu"  # RTX 5060 Blackwell 需 PyTorch 2.7+，先用CPU
            st.info(f"训练设备: CPU (RTX 5060 需 PyTorch 2.7+ 才支持 CUDA)")

            # 检查是否有预训练模型
            if os.path.exists(MODEL_CWRU_PATH):
                try:
                    checkpoint = torch.load(MODEL_CWRU_PATH, map_location="cpu", weights_only=False)
                    st.success(f"已有预训练模型 (验证准确率: {checkpoint.get('val_acc', 0) * 100:.1f}%)")
                except Exception:
                    st.error("模型文件损坏，请重新训练")
            else:
                st.warning("尚未训练 — 点击下方按钮开始训练")

            train_cwru_btn = st.button("开始训练 CWRU 模型", type="primary",
                                       use_container_width=True, key="train_cwru_btn")

        with col_status:
            st.markdown("#### 训练日志")
            log_placeholder = st.empty()
            progress_placeholder = st.empty()

            if train_cwru_btn:
                # 显示训练中的数据信息
                st.info("正在加载 CWRU 轴承数据...")
                try:
                    cwru_data = load_cwru_data(
                        segment_len=CWRU_SEGMENT_LEN,
                        test_size=0.15, val_size=0.15
                    )
                    st.success(f"数据就绪: {len(cwru_data['X_train'])} 训练 / "
                               f"{len(cwru_data['X_val'])} 验证 / "
                               f"{len(cwru_data['X_test'])} 测试 样本")
                except Exception as e:
                    st.error(f"数据加载失败: {e}")
                    st.stop()

                log_placeholder.code("正在启动训练进程...\n", language="text")

                args = [
                    f"--epochs={cwru_epochs}",
                    f"--batch_size={cwru_batch}",
                    f"--lr={cwru_lr}",
                    f"--device={cwru_device}",
                ]

                returncode, output = run_training_script(
                    "train_cwru.py", args, log_placeholder
                )

                if returncode == 0:
                    st.success("训练完成！")
                    load_cwru_model.clear()
                    st.session_state['cwru_trained'] = True
                    try:
                        checkpoint = torch.load(MODEL_CWRU_PATH, map_location="cpu", weights_only=False)
                        if 'history' in checkpoint and checkpoint['history'].get('train_loss'):
                            fig = plot_training_history(checkpoint['history'], "loss")
                            st.pyplot(fig)
                            plt.close(fig)
                            fig = plot_training_history(checkpoint['history'], "acc")
                            st.pyplot(fig)
                            plt.close(fig)
                        st.metric("测试准确率", f"{checkpoint.get('test_acc', 0) * 100:.1f}%")
                    except Exception as e:
                        st.error(f"模型加载异常: {e}")
                else:
                    st.error(f"训练失败 (退出码: {returncode})")

                # 解析训练日志中的关键指标
                metrics_match = re.findall(r'\[METRICS\] (.*)', output)
                if metrics_match:
                    st.markdown("**训练指标**: " + metrics_match[-1])

                # ---- 展示混淆矩阵和传统方法对比 ----
                st.markdown("---")
                st.markdown("### 混淆矩阵")
                cm_path = os.path.join(PROJECT_ROOT, "models", "cwru_cnn_confusion.png")
                if os.path.exists(cm_path):
                    st.image(cm_path, caption="1D-CNN 混淆矩阵", use_container_width=True)

                st.markdown("### 传统方法 vs 深度学习对比")
                cm_cols = st.columns(2)
                svm_cm_path = os.path.join(PROJECT_ROOT, "models", "cwru_svm_confusion.png")
                rf_cm_path = os.path.join(PROJECT_ROOT, "models", "cwru_rf_confusion.png")
                if os.path.exists(svm_cm_path):
                    with cm_cols[0]:
                        st.image(svm_cm_path, caption="SVM 混淆矩阵", use_container_width=True)
                if os.path.exists(rf_cm_path):
                    with cm_cols[1]:
                        st.image(rf_cm_path, caption="Random Forest 混淆矩阵", use_container_width=True)

                # 对比表解析
                comparison_match = re.findall(
                    r'CWRU 模型对比.*?(?:\n.*?)+?(?=\n\n|\Z)', output, re.DOTALL
                )
                if comparison_match:
                    with st.expander("查看完整对比表", expanded=True):
                        st.code(comparison_match[-1], language="text")

    # ---- C-MAPSS 训练 Tab ----
    with tab_cmapss:
        st.markdown("### CNN-LSTM 发动机 RUL 预测模型训练")

        col_config2, col_status2 = st.columns([1, 2])

        with col_config2:
            st.markdown("#### 训练参数")
            cmapss_ds = st.selectbox("数据集", ["FD001", "FD002"],
                                     index=0, key="cmapss_ds_train",
                                     format_func=lambda x: f"{x} ({'单工况' if x == 'FD001' else '6工况'})")
            cmapss_default_epochs = 80 if cmapss_ds == "FD001" else 120
            cmapss_epochs = st.number_input("最大训练轮数", 10, 300,
                                            cmapss_default_epochs, 10, key="cmapss_epochs")
            cmapss_batch = st.selectbox("批次大小", [64, 128, 256, 512], index=1, key="cmapss_batch")
            cmapss_lr = st.selectbox("学习率", [0.01, 0.005, 0.001, 0.0005, 0.0001],
                                     index=2, key="cmapss_lr",
                                     format_func=lambda x: f"{x:.4f}")
            cmapss_device = "cpu"
            st.info(f"训练设备: CPU (RTX 5060 需 PyTorch 2.7+ 才支持 CUDA)")

            cmapss_model_path = os.path.join(PROJECT_ROOT, "models",
                                             f"cmapss_lstm_{cmapss_ds.lower()}_best.pth")
            if os.path.exists(cmapss_model_path):
                try:
                    checkpoint = torch.load(cmapss_model_path, map_location="cpu", weights_only=False)
                    st.success(f"已有预训练模型 (验证 RMSE: {checkpoint.get('best_val_rmse', 0):.1f})")
                except Exception:
                    st.error("模型文件损坏，请重新训练")
            else:
                st.warning("尚未训练 — 点击下方按钮开始训练")

            train_cmapss_btn = st.button("开始训练 C-MAPSS 模型", type="primary",
                                         use_container_width=True, key="train_cmapss_btn")

        with col_status2:
            st.markdown("#### 训练日志")
            log_placeholder2 = st.empty()

            if train_cmapss_btn:
                st.info("正在加载 C-MAPSS 发动机数据...")
                try:
                    cmapss_data = load_cmapss_data()
                    st.success(f"数据就绪: {len(cmapss_data['X_train'])} 训练 / "
                               f"{len(cmapss_data['X_val'])} 验证 窗口")
                except Exception as e:
                    st.error(f"数据加载失败: {e}")
                    st.stop()

                log_placeholder2.code("正在启动训练进程...\n", language="text")

                args = [
                    f"--dataset={cmapss_ds}",
                    f"--epochs={cmapss_epochs}",
                    f"--batch_size={cmapss_batch}",
                    f"--lr={cmapss_lr}",
                    f"--device={cmapss_device}",
                ]

                returncode, output = run_training_script(
                    "train_cmapss.py", args, log_placeholder2
                )

                if returncode == 0:
                    st.success("训练完成！")
                    load_cmapss_model.clear()
                    get_cmapss_data.clear()
                    st.session_state['cmapss_trained'] = True
                    try:
                        checkpoint = torch.load(cmapss_model_path, map_location="cpu", weights_only=False)
                        if 'history' in checkpoint and checkpoint['history'].get('train_loss'):
                            fig = plot_training_history(checkpoint['history'], "loss")
                            st.pyplot(fig)
                            plt.close(fig)
                            fig = plot_training_history(checkpoint['history'], "rmse")
                            st.pyplot(fig)
                            plt.close(fig)
                        st.metric("验证 RMSE", f"{checkpoint.get('best_val_rmse', 0):.1f} 循环")
                    except Exception as e:
                        st.error(f"模型加载异常: {e}")
                else:
                    st.error(f"训练失败 (退出码: {returncode})")

                metrics_match = re.findall(r'\[METRICS\] (.*)', output)
                if metrics_match:
                    st.markdown("**训练指标**: " + metrics_match[-1])


def page_smart_report():
    """智能诊断报告页面"""
    st.title("智能诊断报告中心")
    st.markdown("基于专家知识库的深度诊断分析与知识问答")
    st.markdown("---")

    tab_report, tab_qa = st.tabs(["生成诊断报告", "专家知识问答"])

    with tab_report:
        report_type = st.radio("选择报告类型", ["轴承故障诊断报告", "发动机寿命预测报告"],
                               horizontal=True)

        if report_type == "轴承故障诊断报告":
            st.markdown("### 轴承故障诊断报告（演示）")
            st.markdown("以下为基于专家知识库生成的示例报告，展示各类故障的诊断分析能力。")

            demo_fault = st.selectbox("选择演示故障类型", FAULT_CLASSES)
            demo_conf = st.slider("模拟置信度", 0.5, 1.0, 0.92)

            from llm.report_generator import generate_bearing_report
            probs = [0.0] * len(FAULT_CLASSES)
            probs[FAULT_CLASSES.index(demo_fault)] = demo_conf
            remaining = (1.0 - demo_conf) / (len(FAULT_CLASSES) - 1)
            for i in range(len(probs)):
                if probs[i] == 0:
                    probs[i] = remaining

            report = generate_bearing_report(demo_fault, demo_conf, probs, FAULT_CLASSES)
            st.markdown(report)

            st.download_button("下载示例报告", report,
                               file_name=f"bearing_report_{demo_fault}.md",
                               mime="text/markdown")

        else:
            st.markdown("### 发动机寿命预测报告（演示）")
            st.markdown("以下为基于专家知识库生成的示例报告。")

            demo_rul = st.slider("模拟 RUL 值（循环）", 5, 150, 87)

            from llm.report_generator import generate_engine_report
            demo_trends = {
                "sensor_3": "上升", "sensor_7": "下降",
                "sensor_12": "上升", "sensor_20": "上升",
            }
            report = generate_engine_report(
                rul_pred=demo_rul, engine_id=42,
                sensor_data=demo_trends,
            )
            st.markdown(report)

    with tab_qa:
        st.markdown("### 专家知识问答")
        st.markdown("向 AI 专家系统提问工业设备智能运维相关问题。")

        # 快捷问题
        st.markdown("**快捷问题**")
        quick_qs = [
            "什么是轴承故障诊断",
            "什么是RUL",
            "为什么要做预测性维护",
            "这个项目的算法",
            "CWRU数据集",
            "CMAPSS数据集",
        ]
        q_cols = st.columns(3)
        for i, q in enumerate(quick_qs):
            with q_cols[i % 3]:
                if st.button(q, key=f"quick_q_{i}", use_container_width=True):
                    st.session_state['qa_question'] = q

        # 自定义问题
        user_q = st.text_input(
            "输入你的问题",
            value=st.session_state.get('qa_question', ''),
            placeholder="例如：什么是轴承故障诊断？如何判断外圈故障？"
        )

        if user_q:
            from llm.expert_system import answer_question

            with st.spinner("专家系统分析中..."):
                answer = answer_question(user_q)

            if answer:
                st.markdown("---")
                st.markdown("### 专家答复")
                st.info(answer)
            else:
                st.markdown("---")
                st.warning("抱歉，当前知识库中暂无该问题的答案。以下是相关建议：")
                st.markdown("""
                您可以尝试询问：
                - 轴承故障诊断相关原理
                - 振动信号分析方法
                - RUL 预测的概念和方法
                - 预测性维护的优势
                - CWRU / C-MAPSS 数据集介绍
                """)


# ============================================================================
# 主入口
# ============================================================================

def main():
    """Streamlit 主入口"""

    # ---- 侧边栏导航 ----
    with st.sidebar:
        st.markdown("## 智能运维平台")
        st.markdown("---")

        page = st.radio(
            "导航",
            ["首页", "轴承故障诊断", "发动机寿命预测",
             "模型训练", "智能报告"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### 系统状态")

        # 环境检查
        device_str = "CPU"
        if torch.cuda.is_available():
            device_str = f"GPU: {torch.cuda.get_device_name(0)}"
        else:
            device_str = "CPU (RTX 5060 — 待 PyTorch 2.7+)"
        st.markdown(f"- 设备: **{device_str}**")

        # 模型状态
        cwru_ready = os.path.exists(MODEL_CWRU_PATH)
        cmapss_fd001_ready = os.path.exists(MODEL_CMAPSS_FD001_PATH) or os.path.exists(MODEL_CMAPSS_PATH)
        cmapss_fd002_ready = os.path.exists(MODEL_CMAPSS_FD002_PATH)

        st.markdown(f"- CWRU 模型: {'**已就绪**' if cwru_ready else '*未训练*'}")
        st.markdown(f"- C-MAPSS FD001: {'**已就绪**' if cmapss_fd001_ready else '*未训练*'}")
        st.markdown(f"- C-MAPSS FD002: {'**已就绪**' if cmapss_fd002_ready else '*未训练*'}")

        # FD002 数据状态
        fd002_data_ready = os.path.exists(os.path.join(PROJECT_ROOT, "data", "cmapss", "train_FD002.txt"))
        st.markdown(f"- FD002 数据: {'**已就绪**' if fd002_data_ready else '*未下载*'}")

        # 数据状态
        data_ready = os.path.exists(
            os.path.join(PROJECT_ROOT, "data", "cwru", "105.mat")
        )
        st.markdown(f"- 数据集: {'**已就绪**' if data_ready else '*未下载*'}")

        st.markdown("---")
        st.markdown("*自动化专业 人工智能大作业*")
        st.markdown("*工业设备智能运维平台*")

    # ---- 路由 ----
    if page == "首页":
        page_home()
    elif page == "轴承故障诊断":
        page_bearing_diagnosis()
    elif page == "发动机寿命预测":
        page_engine_prediction()
    elif page == "模型训练":
        page_model_training()
    elif page == "智能报告":
        page_smart_report()


if __name__ == "__main__":
    main()
