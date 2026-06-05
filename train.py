"""
猫狗图像分类系统 - 训练模块
包含训练循环、验证循环、断点续训支持
"""

import os
import json
import time

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

import config


# ==================== 训练日志管理 ====================
class TrainingLogger:
    """训练日志记录器，支持保存/加载"""

    def __init__(self, log_path: str = config.TRAIN_LOG_PATH):
        self.log_path = log_path
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
        }
        self.best_val_acc = 0.0
        self.start_epoch = 0

    def save(self):
        """保存当前训练状态到 JSON 文件"""
        log_data = {
            "history": self.history,
            "best_val_acc": self.best_val_acc,
            "start_epoch": self.start_epoch,
        }
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)

    def load(self) -> bool:
        """从 JSON 文件加载训练状态"""
        if not os.path.exists(self.log_path):
            return False
        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                log_data = json.load(f)
            self.history = log_data.get("history", self.history)
            self.best_val_acc = log_data.get("best_val_acc", 0.0)
            self.start_epoch = log_data.get("start_epoch", 0)
            print(f"[断点续训] 已加载训练日志:")
            print(f"  已完成 {self.start_epoch} 轮训练")
            print(f"  历史最佳验证准确率: {self.best_val_acc:.4f}")
            return True
        except Exception as e:
            print(f"[警告] 加载训练日志失败: {e}")
            return False

    def record_epoch(self, train_loss, train_acc, val_loss, val_acc, lr):
        """记录一个 epoch 的指标"""
        self.history["train_loss"].append(train_loss)
        self.history["train_acc"].append(train_acc)
        self.history["val_loss"].append(val_loss)
        self.history["val_acc"].append(val_acc)
        self.history["lr"].append(lr)


# ==================== 单个 Epoch 训练 ====================
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    执行一个 epoch 的训练

    Returns:
        avg_loss: 平均损失
        accuracy: 准确率
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计指标
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 打印批次进度（每10个batch打印一次）
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
            print(f"  Batch [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f}")

    avg_loss = running_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# ==================== 单个 Epoch 验证 ====================
def validate(model, val_loader, criterion, device):
    """
    在验证集上评估模型

    Returns:
        avg_loss: 平均损失
        accuracy: 准确率
        all_preds: 所有预测值列表
        all_labels: 所有真实标签列表
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels) if criterion is not None else 0.0

            if criterion is not None:
                running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = running_loss / total
    accuracy = correct / total

    return avg_loss, accuracy, all_preds, all_labels


# ==================== 完整训练流程 ====================
def train_model(model, train_loader, val_loader,
                resume: bool = False, logger: TrainingLogger = None):
    """
    完整的训练与验证流程

    Args:
        model: 模型实例
        train_loader: 训练集 DataLoader
        val_loader: 验证集 DataLoader
        resume: 是否从断点续训
        logger: 训练日志记录器（若为 None 则新建）

    Returns:
        logger: 包含完整训练历史的日志记录器
    """
    device = next(model.parameters()).device

    # 初始化日志
    if logger is None:
        logger = TrainingLogger()

    # 断点续训：加载历史状态
    if resume and logger.load():
        start_epoch = logger.start_epoch
        best_val_acc = logger.best_val_acc
    else:
        start_epoch = 0
        best_val_acc = 0.0

    # 损失函数、优化器、学习率调度器
    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = StepLR(
        optimizer,
        step_size=config.LR_STEP_SIZE,
        gamma=config.LR_GAMMA,
    )

    # 断点续训时跳过已完成的 epoch
    for _ in range(start_epoch):
        scheduler.step()

    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)
    print(f"优化器:     SGD (lr={config.LEARNING_RATE}, momentum={config.MOMENTUM})")
    print(f"权重衰减:   {config.WEIGHT_DECAY}")
    print(f"学习率策略: StepLR (每{config.LR_STEP_SIZE}轮 x{config.LR_GAMMA})")
    print(f"总轮次:     {config.NUM_EPOCHS} (从第{start_epoch + 1}轮开始)")
    print("=" * 60 + "\n")

    total_start_time = time.time()

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        epoch_start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\n--- Epoch [{epoch + 1}/{config.NUM_EPOCHS}] (lr={current_lr:.6f}) ---")

        # ---- 训练阶段 ----
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # ---- 验证阶段 ----
        val_loss, val_acc, val_preds, val_labels = validate(
            model, val_loader, criterion, device
        )

        # ---- 学习率衰减 ----
        scheduler.step()

        # ---- 记录本轮指标 ----
        logger.record_epoch(train_loss, train_acc, val_loss, val_acc, current_lr)
        logger.start_epoch = epoch + 1

        epoch_time = time.time() - epoch_start_time

        # ---- 打印结果 ----
        print(f"\n  训练 -> Loss: {train_loss:.4f}, Acc: {train_acc:.4f} ({train_acc*100:.2f}%)")
        print(f"  验证 -> Loss: {val_loss:.4f}, Acc: {val_acc:.4f} ({val_acc*100:.2f}%)")
        print(f"  耗时: {epoch_time:.1f}s")

        # ---- 保存最佳模型 ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            logger.best_val_acc = best_val_acc
            torch.save(
                model.state_dict(),
                config.BEST_MODEL_PATH,
            )
            print(f"  [*] 最佳模型已保存! (Val Acc: {best_val_acc:.4f})")

        # ---- 保存最新模型（用于断点续训） ----
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
        }
        torch.save(checkpoint, config.LATEST_MODEL_PATH)

        # ---- 保存训练日志 ----
        logger.save()

    total_time = time.time() - total_start_time
    print("\n" + "=" * 60)
    print(f"训练完成! 总耗时: {total_time/60:.1f} 分钟")
    print(f"最佳验证准确率: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"最佳模型路径: {config.BEST_MODEL_PATH}")
    print("=" * 60 + "\n")

    return logger
