"""
猫狗图像分类系统 - 数据集模块
=====================================

数据集来源: Microsoft Cats vs Dogs 数据集
  - 该数据集与 Kaggle 竞赛 "Dogs vs. Cats" 同源
  - 由微软研究院 (Microsoft Research) 公开提供，无需登录权限
  - 官方下载地址:
    https://www.microsoft.com/en-us/download/details.aspx?id=54765
    通过点击页面中的 Download 按钮可获取 kagglecatsanddogs_3367a.zip 文件（约 800 MB）
  - 解压后目录结构: PetImages/Cat/*.jpg 和 PetImages/Dog/*.jpg

使用 torchvision.datasets.ImageFolder 直接读取本地 PetImages 文件夹，
按 VAL_RATIO 随机划分为训练集和验证集。
"""

import os

import torch
from torch.utils.data import DataLoader, Dataset, random_split
import torchvision.datasets as datasets
import torchvision.transforms as transforms

import config


# ==================== 数据变换定义 ====================
def get_train_transform():
    """训练集数据增强变换（增强版）"""
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.RandomCrop(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),                          # 随机旋转 ±15°
        transforms.ColorJitter(brightness=0.2, contrast=0.2,            # 随机调整亮度/对比度/饱和度
                              saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.3),                                # 随机擦除（模拟遮挡）
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_val_transform():
    """验证集/测试集数据变换（无随机性）"""
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_inference_transform():
    """单张图片推理时的变换（与验证集相同）"""
    return get_val_transform()


# ==================== 数据加载函数 ====================
def load_dataset():
    """
    从本地 PetImages 文件夹加载猫狗数据集，
    并划分为训练集和验证集

    目录结构要求:
        PetImages/
        ├── Cat/       (标签 0)
        │   ├── 0.jpg
        │   ├── 1.jpg
        │   └── ...
        └── Dog/       (标签 1)
            ├── 0.jpg
            ├── 1.jpg
            └── ...

    流程:
      1. 使用 ImageFolder 加载全部数据（自动按文件夹名识别类别）
      2. 按 VAL_RATIO 随机划分为训练集和验证集
      3. 分别应用不同的 transform 后创建 DataLoader

    Returns:
        train_loader: 训练集 DataLoader
        val_loader:   验证集 DataLoader
    """
    # ---- 第一步：加载全部数据 ----
    print("=" * 55)
    print("正在加载数据集 (ImageFolder)")
    print("=" * 55)
    print(f"  数据集路径: {config.DATA_DIR}")

    if not os.path.exists(config.DATA_DIR):
        raise FileNotFoundError(
            f"\n[错误] 数据集目录不存在: {config.DATA_DIR}\n"
            f"请先下载数据集并解压到项目根目录:\n"
            f"  官方地址: https://www.microsoft.com/en-us/download/details.aspx?id=54765\n"
            f"  下载文件: kagglecatsanddogs_3367a.zip (约 800 MB)\n"
            f"  解压后将 PetImages 文件夹放置于项目根目录即可"
        )

    full_dataset = datasets.ImageFolder(
        root=config.DATA_DIR,
        transform=None,           # 先不应用 transform，划分后再分别设置
    )

    print(f"  发现类别: {full_dataset.classes}")
    print(f"  类别索引映射: {full_dataset.class_to_idx}")
    print(f"  总样本数: {len(full_dataset)}")

    # ---- 第二步：随机划分训练集 / 验证集 ----
    total_size = len(full_dataset)
    val_size = int(total_size * config.VAL_RATIO)
    train_size = total_size - val_size

    train_dataset_raw, val_dataset_raw = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),   # 固定随机种子保证可复现
    )

    print(f"\n数据集划分:")
    print(f"  训练集: {train_size} 张 ({train_size / total_size * 100:.1f}%)")
    print(f"  验证集: {val_size} 张 ({val_size / total_size * 100:.1f}%)")

    # ---- 第三步：分别设置 transform ----
    class TransformedSubset(torch.utils.data.Subset):
        """带独立 transform 的 Subset 包装器，自动跳过损坏图片"""

        def __init__(self, subset, transform):
            # 预扫描：过滤掉无法正常读取的损坏图片
            from PIL import Image, UnidentifiedImageError
            valid_indices = []
            for i in subset.indices:
                path, _ = subset.dataset.samples[i]
                try:
                    with Image.open(path) as img:
                        img.verify()  # 验证文件完整性
                    valid_indices.append(i)
                except (UnidentifiedImageError, IOError, OSError):
                    print(f"  [警告] 跳过损坏图片: {path}")

            super().__init__(subset.dataset, valid_indices)
            self.transform = transform

        def __getitem__(self, idx):
            image, label = self.dataset[self.indices[idx]]
            if self.transform:
                image = self.transform(image)
            return image, label

        def __getitems__(self, indices):
            return [self.__getitem__(idx) for idx in indices]

    train_dataset = TransformedSubset(train_dataset_raw, get_train_transform())
    val_dataset = TransformedSubset(val_dataset_raw, get_val_transform())

    # ---- 第四步：创建 DataLoader ----
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,               # Windows 下设为 0 避免多进程问题
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    print(f"\nDataLoader 创建完成:")
    print(f"  训练集批次数: {len(train_loader)}")
    print(f"  验证集批次数: {len(val_loader)}")
    print(f"  批大小: {config.BATCH_SIZE}")

    return train_loader, val_loader
