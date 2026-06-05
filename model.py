"""
猫狗图像分类系统 - 模型定义模块
基于 AlexNet，使用 ImageNet 预训练权重进行迁移学习
"""

import torch
import torch.nn as nn
import torchvision.models as models

import config


def build_model(device: str = config.DEVICE, pretrained: bool = True) -> nn.Module:
    """
    构建 AlexNet 模型（支持迁移学习）

    使用 torchvision 内置的 ImageNet 预训练 AlexNet，
    替换最后一层全连接为二分类输出（猫/狗）。

    Args:
        device: 目标设备 ('cuda' 或 'cpu')
        pretrained: 是否加载 ImageNet 预训练权重

    Returns:
        model: 已移至设备的 AlexNet 实例
    """
    # ---- 加载预训练 AlexNet ----
    if pretrained:
        weights = models.AlexNet_Weights.IMAGENET1K_V1
        model = models.alexnet(weights=weights)
        print("[迁移学习] 已加载 ImageNet 预训练权重 (AlexNet_Weights.IMAGENET1K_V1)")
    else:
        model = models.alexnet(weights=None)
        print("[从头训练] 未使用预训练权重")

    # ---- 替换分类头：1000 类 -> 2 类 (猫/狗) ----
    in_features = model.classifier[6].in_features   # 原始最后一层输入维度 = 4096
    model.classifier[6] = nn.Linear(in_features, config.NUM_CLASSES)

    # ---- 对新初始化的分类层做权重初始化 ----
    nn.init.normal_(model.classifier[6].weight, 0, 0.01)
    nn.init.constant_(model.classifier[6].bias, 0)

    model = model.to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'='*50}")
    print(f"模型结构 - AlexNet ({'预训练微调' if pretrained else '随机初始化'})")
    print(f"{'='*50}")
    print(model)
    print(f"\n总参数量:     {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"运行设备:     {device}")
    print(f"{'='*50}\n")

    return model
