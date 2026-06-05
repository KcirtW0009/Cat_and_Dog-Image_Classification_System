"""
猫狗图像分类系统 - 配置参数模块
集中管理所有超参数、路径和训练配置
"""

import os

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")
RESULT_DIR = os.path.join(BASE_DIR, "results")

# 确保目录存在
for _dir in [MODEL_SAVE_DIR, LOG_DIR, RESULT_DIR]:
    os.makedirs(_dir, exist_ok=True)

BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_alexnet.pth")
LATEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "latest_alexnet.pth")
TRAIN_LOG_PATH = os.path.join(LOG_DIR, "training_log.json")

# ==================== 数据集配置 ====================
#
# 数据集来源: Microsoft Cats vs Dogs 数据集
#   - 该数据集与 Kaggle 竞赛 "Dogs vs. Cats" 同源
#   - 由微软研究院 (Microsoft Research) 公开提供，无需登录权限
#   - 官方下载地址:
#     https://www.microsoft.com/en-us/download/details.aspx?id=54765
#     通过点击页面中的 Download 按钮可获取 kagglecatsanddogs_3367a.zip 文件（约 800 MB）
#   - 解压后目录结构为 PetImages/Cat/ 和 PetImages/Dog/
#
DATA_DIR = os.path.join(BASE_DIR, "PetImages")    # 本地数据集根目录 (Cat/ 和 Dog/ 子文件夹)
IMAGE_SIZE = 227                  # AlexNet 标准输入尺寸
RESIZE_SIZE = 256                 # 预处理时先 resize 到此尺寸
VAL_RATIO = 0.2                   # 验证集占比 20%

# ==================== 模型配置 ====================
NUM_CLASSES = 2                   # 猫(0) / 狗(1)
DROPOUT_RATE = 0.5                # 全连接层 dropout 概率
USE_PRETRAINED = True             # 是否使用 ImageNet 预训练权重（迁移学习）

# ==================== 训练超参数 ====================
BATCH_SIZE = 64                   # 批大小（可根据显存调整）
NUM_EPOCHS = 15                   # 训练轮次（迁移学习+增强数据，适当增加）
LEARNING_RATE = 0.0001            # 初始学习率（迁移学习用较小值，避免破坏预训练特征）
MOMENTUM = 0.9                    # SGD 动量
WEIGHT_DECAY = 1e-4               # L2 正则化系数

# 学习率衰减策略
LR_STEP_SIZE = 5                  # 每 step_size 个 epoch 衰减一次
LR_GAMMA = 0.1                    # 衰减倍率（第6轮起 lr=0.0001）

# ==================== 数据增强归一化参数 (ImageNet 统计量) ====================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ==================== 设备配置 ====================
DEVICE = "cuda"                   # 优先使用 GPU

# ==================== 类别标签映射 ====================
CLASS_NAMES = ["cat", "dog"]
LABEL_MAP = {0: "cat", 1: "dog"}

# ==================== 可视化配置 ====================
FIG_DPI = 150                     # 图片保存 DPI
FIG_SIZE = (10, 5)                # 图表默认尺寸
