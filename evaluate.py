"""
猫狗图像分类系统 - 评估与结果分析模块
包含训练曲线绘制、混淆矩阵、分类报告等可视化功能
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import config


# ==================== 训练曲线绘制 ====================
def plot_training_curves(history: dict, save_dir: str = config.RESULT_DIR):
    """
    绘制并保存训练/验证的损失曲线和准确率曲线

    Args:
        history: 包含 train_loss, val_loss, train_acc, val_acc 的字典
        save_dir: 图片保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs_range = range(1, len(history["train_loss"]) + 1)

    # ---- 损失曲线 ----
    plt.figure(figsize=config.FIG_SIZE, dpi=config.FIG_DPI)
    plt.plot(epochs_range, history["train_loss"], "b-o", label="Train Loss", linewidth=2, markersize=5)
    plt.plot(epochs_range, history["val_loss"], "r-s", label="Val Loss", linewidth=2, markersize=5)
    plt.title("Training & Validation Loss", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_path = os.path.join(save_dir, "loss_curve.png")
    plt.savefig(loss_path, dpi=config.FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"损失曲线已保存: {loss_path}")

    # ---- 准确率曲线 ----
    plt.figure(figsize=config.FIG_SIZE, dpi=config.FIG_DPI)
    plt.plot(epochs_range, [a * 100 for a in history["train_acc"]],
             "b-o", label="Train Acc", linewidth=2, markersize=5)
    plt.plot(epochs_range, [a * 100 for a in history["val_acc"]],
             "r-s", label="Val Acc", linewidth=2, markersize=5)
    plt.title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 105])
    plt.tight_layout()
    acc_path = os.path.join(save_dir, "accuracy_curve.png")
    plt.savefig(acc_path, dpi=config.FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"准确率曲线已保存: {acc_path}")


# ==================== 混淆矩阵绘制 ====================
def plot_confusion_matrix(y_true: list, y_pred: list,
                          save_dir: str = config.RESULT_DIR):
    """
    绘制并保存混淆矩阵热力图

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        save_dir: 图片保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5), dpi=config.FIG_DPI)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        annot_kws={"size": 16, "fontweight": "bold"},
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=config.FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"混淆矩阵已保存: {cm_path}")

    return cm


# ==================== 分类报告打印 ====================
def print_classification_report(y_true: list, y_pred: list):
    """
    打印详细的分类报告（precision, recall, f1-score）

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
    """
    report = classification_report(
        y_true, y_pred,
        target_names=config.CLASS_NAMES,
        digits=4,
    )
    print("\n" + "=" * 60)
    print("分类报告 (Classification Report)")
    print("=" * 60)
    print(report)
    print("=" * 60)


# ==================== 综合评估函数 ====================
def evaluate_and_analyze(model, val_loader, device, history: dict):
    """
    加载最佳模型权重，在验证集上进行最终评估，
    并生成所有分析图表和报告

    Args:
        model: 模型实例
        val_loader: 验证集 DataLoader
        device: 运行设备
        history: 训练历史记录字典

    Returns:
        final_accuracy: 最终验证集准确率
    """
    from train import validate

    # ---- 加载最佳模型 ----
    if os.path.exists(config.BEST_MODEL_PATH):
        model.load_state_dict(torch.load(config.BEST_MODEL_PATH, map_location=device))
        print(f"\n已加载最佳模型: {config.BEST_MODEL_PATH}")
    else:
        print("[警告] 未找到最佳模型文件，使用当前模型权重")

    # ---- 在验证集上最终评估 ----
    print("\n正在进行最终评估...")
    import torch.nn as nn
    criterion = nn.CrossEntropyLoss()
    val_loss, val_accuracy, all_preds, all_labels = validate(model, val_loader, criterion, device)

    print(f"\n最终评估结果:")
    print(f"  验证损失 (Loss): {val_loss:.4f}")
    print(f"  验证准确率 (Acc): {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")

    # ---- 绘制训练曲线 ----
    plot_training_curves(history)

    # ---- 绘制混淆矩阵 ----
    plot_confusion_matrix(all_labels, all_preds)

    # ---- 打印分类报告 ----
    print_classification_report(all_labels, all_preds)

    return val_accuracy


# 避免模块导入时的循环依赖问题
import torch
