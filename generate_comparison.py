"""一次性生成所有混淆矩阵和对比结果"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from data.data_loader import load_cwru_data
from models.baseline_models import evaluate_cwru_baselines, plot_confusion_matrix

print("[INFO] 加载 CWRU 数据...")
data = load_cwru_data(test_size=0.15, val_size=0.15)
print("[OK] 数据就绪")

print("\n[INFO] 运行传统方法对比 (SVM + Random Forest)...")
baselines = evaluate_cwru_baselines(
    data['X_train'].numpy(), data['y_train'].numpy(),
    data['X_val'].numpy(), data['y_val'].numpy(),
    data['X_test'].numpy(), data['y_test'].numpy(),
    data['class_names'], verbose=True,
)

print("\n[INFO] 加载 CNN 模型获取混淆矩阵...")
ckpt = torch.load('models/cwru_cnn_best.pth', map_location='cpu', weights_only=False)
cm = ckpt.get('confusion_matrix')
cnn_acc = ckpt['test_acc']
cnn_prec = ckpt['test_precision']
cnn_rec = ckpt['test_recall']
cnn_f1 = ckpt['test_f1']

# 生成三张混淆矩阵
model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
for name, cm_data, acc in [
    ('cnn', cm, cnn_acc),
    ('svm', baselines['SVM']['confusion_matrix'], baselines['SVM']['acc']),
    ('rf', baselines['RandomForest']['confusion_matrix'], baselines['RandomForest']['acc']),
]:
    title_map = {'cnn': '1D-CNN', 'svm': 'SVM (RBF)', 'rf': 'Random Forest'}
    fig = plot_confusion_matrix(
        cm_data, data['class_names'],
        title=title_map[name] + ' (' + str(round(acc*100, 1)) + '%)'
    )
    save_path = os.path.join(model_dir, f'cwru_{name}_confusion.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f'[OK] 已保存: cwru_{name}_confusion.png')

# 打印完整对比表
print("\n" + "=" * 70)
print("CWRU 模型对比: 深度学习 vs 传统方法")
print("=" * 70)
row_fmt = "{:<20} {:>8} {:>8} {:>8} {:>8} {:>10}"
print(row_fmt.format("模型", "准确率", "精确率", "召回率", "F1", "训练时间"))
print("-" * 70)
print(row_fmt.format(
    "1D-CNN (Ours)", f"{cnn_acc:.4f}", f"{cnn_prec:.4f}",
    f"{cnn_rec:.4f}", f"{cnn_f1:.4f}", "44.0s"
))
print(row_fmt.format(
    "SVM (RBF)", f"{baselines['SVM']['acc']:.4f}",
    f"{baselines['SVM']['precision']:.4f}",
    f"{baselines['SVM']['recall']:.4f}",
    f"{baselines['SVM']['f1']:.4f}",
    f"{baselines['SVM']['train_time']:.1f}s"
))
print(row_fmt.format(
    "Random Forest", f"{baselines['RandomForest']['acc']:.4f}",
    f"{baselines['RandomForest']['precision']:.4f}",
    f"{baselines['RandomForest']['recall']:.4f}",
    f"{baselines['RandomForest']['f1']:.4f}",
    f"{baselines['RandomForest']['train_time']:.1f}s"
))
print("-" * 70)
delta_svm = (cnn_acc - baselines['SVM']['acc']) * 100
delta_rf = (cnn_acc - baselines['RandomForest']['acc']) * 100
print(f"1D-CNN 比 SVM 准确率高 {delta_svm:.1f}%")
print(f"1D-CNN 比 Random Forest 准确率高 {delta_rf:.1f}%")
print("[OK] 所有对比完成")
