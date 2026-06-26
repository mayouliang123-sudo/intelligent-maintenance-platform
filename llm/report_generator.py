# -*- coding: utf-8 -*-
"""
智能诊断报告生成器

根据模型预测结果和专家知识，生成结构化的 Markdown 诊断报告。
可在 Streamlit 中渲染或导出为文本文件。
"""

from datetime import datetime

from llm.expert_system import (
    get_fault_analysis, get_rul_analysis,
    CWRU_FAULT_KNOWLEDGE, TURBOFAN_KNOWLEDGE,
    BEARING_SPECS,
)


def generate_bearing_report(fault_class, confidence, all_probs, class_names):
    """
    生成轴承故障诊断报告。

    Parameters
    ----------
    fault_class : str — 预测故障类别
    confidence : float — 置信度
    all_probs : list — 所有类别的概率分布
    class_names : list — 类别名称列表
    signal_info : dict or None — 信号元信息

    Returns
    -------
    str — Markdown 格式的完整诊断报告
    """
    analysis = get_fault_analysis(fault_class, confidence)

    lines = []
    lines.append("# 轴承故障智能诊断报告")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ---- 诊断概览 ----
    lines.append("## 一、诊断概览")
    lines.append("")
    lines.append(f"| 项目 | 内容 |")
    lines.append(f"|------|------|")
    lines.append(f"| 诊断结果 | **{fault_class}** |")
    lines.append(f"| 置信度 | {confidence * 100:.1f}% |")
    lines.append(f"| 诊断时间 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |")
    lines.append(f"| 模型类型 | 1D-CNN 深度学习模型 |")
    lines.append(f"| 传感器 | 驱动端加速度计 (DE) |")
    lines.append(f"| 采样频率 | 12 kHz |")
    lines.append("")

    # ---- 各类别概率分布 ----
    lines.append("### 各类别置信度")
    lines.append("")
    lines.append("| 类别 | 概率 | 柱状图 |")
    lines.append("|------|------|--------|")
    for name, prob in zip(class_names, all_probs):
        bar = "#" * int(prob * 30)
        marker = " <-- 预测结果" if name == fault_class else ""
        lines.append(f"| {name} | {prob * 100:.1f}% | {bar}{marker} |")
    lines.append("")

    # ---- 故障特征分析 ----
    lines.append("## 二、故障特征分析")
    lines.append("")

    if "振动特征" in analysis:
        lines.append(f"### 振动信号特征")
        lines.append(f"{analysis.get('振动特征', '')}")
        lines.append("")
        lines.append(f"### 时域特征")
        lines.append(f"{analysis.get('时域特征', '')}")
        lines.append("")
        lines.append(f"### 频域特征")
        lines.append(f"{analysis.get('频域特征', '')}")
        lines.append("")

    if "故障机理" in analysis:
        lines.append(f"### 故障机理")
        lines.append(f"{analysis.get('故障机理', '')}")
        lines.append("")

    # ---- 轴承参数 ----
    lines.append("### 轴承技术参数")
    lines.append("")
    lines.append("| 参数 | 值 |")
    lines.append("|------|----|")
    for key, val in BEARING_SPECS.items():
        lines.append(f"| {key} | {val} |")
    lines.append("")

    # ---- 根因与建议 ----
    lines.append("## 三、根因分析与维护建议")
    lines.append("")

    if "常见原因" in analysis:
        lines.append("### 可能的故障原因")
        for i, cause in enumerate(analysis.get("常见原因", []), 1):
            lines.append(f"{i}. {cause}")
        lines.append("")

    if "维护建议" in analysis:
        lines.append("### 维护行动建议")
        for i, rec in enumerate(analysis.get("维护建议", []), 1):
            lines.append(f"{i}. {rec}")
        lines.append("")

    lines.append(f"### 紧急程度评估")
    urgency = analysis.get("紧急程度", "未知")
    lines.append(f"**{urgency}**")
    lines.append("")

    # ---- 置信度评估 ----
    lines.append("## 四、评估说明")
    lines.append("")
    lines.append(f"{analysis.get('置信度评估', '')}")
    lines.append("")
    lines.append("*本报告由 AI 智能诊断系统自动生成，基于深度学习模型预测结果和专家知识库。*")
    lines.append("*诊断结果仅供参考，实际维护决策应结合现场工程师的专业判断。*")

    return "\n".join(lines)


def generate_engine_report(rul_pred, sensor_data=None, engine_id=None,
                           feature_names=None):
    """
    生成航空发动机 RUL 预测报告。

    Parameters
    ----------
    rul_pred : float — 预测的 RUL 值
    sensor_data : dict or None — 传感器趋势数据 {sensor_name: trend_desc}
    engine_id : int or None — 发动机编号
    feature_names : list or None — 特征名称列表

    Returns
    -------
    str — Markdown 格式的完整诊断报告
    """
    analysis = get_rul_analysis(rul_pred, sensor_data)

    lines = []
    lines.append("# 航空发动机剩余寿命预测报告")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ---- 预测概览 ----
    lines.append("## 一、预测概览")
    lines.append("")
    lines.append("| 项目 | 内容 |")
    lines.append("|------|------|")
    if engine_id is not None:
        lines.append(f"| 发动机编号 | #{int(engine_id)} |")
    lines.append(f"| 预测 RUL | **{rul_pred:.0f}** 循环 |")
    lines.append(f"| 维修等级 | **{analysis.get('维修等级', '未知')}** |")
    lines.append(f"| 数据来源 | NASA C-MAPSS FD001 |")
    lines.append(f"| 模型类型 | CNN-LSTM 混合深度学习模型 |")
    lines.append(f"| 输入特征 | 17 个（3 工况 + 14 传感器）|")
    lines.append(f"| 时间窗 | 30 循环 |")
    lines.append("")

    # ---- 维修建议 ----
    lines.append("## 二、维修建议")
    lines.append("")
    lines.append(f"> **{analysis.get('维修建议', '')}**")
    lines.append("")

    # RUL 仪表盘（文本版）
    lines.append("### RUL 状态指示器")
    lines.append("")
    max_rul = 150
    bar_len = 40
    filled = min(int(rul_pred / max_rul * bar_len), bar_len)
    bar = "#" * filled + "-" * (bar_len - filled)
    lines.append(f"```")
    lines.append(f"[{bar}] {rul_pred:.0f} / {max_rul}")
    lines.append(f"```")
    lines.append("")

    # 阈值判定
    for level_name, threshold in TURBOFAN_KNOWLEDGE["维修建议阈值"].items():
        if rul_pred >= threshold["min"]:
            current_level = level_name
            break
    else:
        current_level = "危险"

    lines.append("| 等级 | 阈值 | 当前状态 |")
    lines.append("|------|------|----------|")
    for level_name in ["正常", "注意", "警告", "危险"]:
        threshold = TURBOFAN_KNOWLEDGE["维修建议阈值"][level_name]
        mark = " <-- 当前" if level_name == current_level else ""
        lines.append(f"| {level_name} | RUL >= {threshold['min']} | "
                     f"{threshold['建议'][:30]}...{mark} |")
    lines.append("")

    # ---- 退化模式分析 ----
    if analysis.get("匹配退化模式"):
        lines.append("## 三、退化模式匹配")
        lines.append("")
        for mode in analysis["匹配退化模式"]:
            lines.append(f"### {mode['名称']}")
            lines.append(f"**RUL 阶段**: {mode.get('RUL阶段', '未知')}")
            lines.append("")
            lines.append(f"**退化机理**: {mode['机理']}")
            lines.append("")
            lines.append("**关键指标**:")
            for indicator in mode["关键指标"]:
                lines.append(f"- {indicator}")
            lines.append("")
    else:
        lines.append("## 三、退化模式分析")
        lines.append("")
        lines.append("当前传感器趋势未明确匹配已知退化模式，建议持续监测关键指标变化。")
        lines.append("")

    # ---- 传感器趋势解读 ----
    if sensor_data:
        lines.append("## 四、传感器趋势解读")
        lines.append("")
        lines.append("| 传感器 | 趋势 | 解读 |")
        lines.append("|--------|------|------|")
        for sensor_id, trend in sensor_data.items():
            sensor_info = TURBOFAN_KNOWLEDGE["传感器趋势解读"].get(sensor_id, {})
            name = sensor_info.get("name", sensor_id)
            if "上升" in trend:
                meaning = sensor_info.get("上升含义", "—")
            elif "下降" in trend:
                meaning = sensor_info.get("下降含义", "—")
            else:
                meaning = sensor_info.get("趋势", "—")
            lines.append(f"| {name} ({sensor_id}) | {trend} | {meaning} |")
        lines.append("")

    # ---- 评估说明 ----
    lines.append("## 五、评估说明")
    lines.append("")
    lines.append(f"预测误差参考: 模型在测试集上的典型 RMSE 约为 15-20 循环。")
    lines.append(f"实际 RUL 可能在 {max(0, rul_pred - 20):.0f} ~ {rul_pred + 20:.0f} 循环范围内。")
    lines.append("")
    lines.append("*本报告由 AI 智能诊断系统自动生成，基于深度学习模型预测结果和专家知识库。*")
    lines.append("*实际维护决策应遵循发动机制造商的维护手册和相关适航规定。*")

    return "\n".join(lines)


def generate_training_report(task_name, metrics, history=None):
    """
    生成模型训练完成后的简要报告。

    Parameters
    ----------
    task_name : str — "CWRU 轴承故障诊断" or "C-MAPSS 寿命预测"
    metrics : dict — 训练指标
    history : dict or None — 训练历史

    Returns
    -------
    str — Markdown 格式训练报告
    """
    lines = []
    lines.append(f"# {task_name} — 模型训练报告")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 训练指标")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|------|----|")
    for key, val in metrics.items():
        if isinstance(val, float):
            lines.append(f"| {key} | {val:.4f} |")
        else:
            lines.append(f"| {key} | {val} |")
    lines.append("")

    if history:
        lines.append("## 训练过程")
        lines.append("")
        lines.append(f"- 总训练轮数: {len(history.get('train_loss', []))}")
        lines.append(f"- 最终训练损失: {history.get('train_loss', [0])[-1]:.4f}")
        lines.append(f"- 最终验证损失: {history.get('val_loss', [0])[-1]:.4f}")
        if 'val_acc' in history:
            lines.append(f"- 最终验证准确率: {history.get('val_acc', [0])[-1] * 100:.2f}%")
        if 'val_rmse' in history:
            lines.append(f"- 最终验证 RMSE: {history.get('val_rmse', [0])[-1]:.2f}")
        lines.append("")

    lines.append("*模型已保存，可在诊断页面中加载使用。*")
    return "\n".join(lines)
