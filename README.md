# Cat & Dog Image Classification System (AlexNet)

基于 **AlexNet + ImageNet 预训练迁移学习** 的猫狗图像二分类系统，在 Microsoft Cats vs Dogs 数据集上达到 **97.04%** 验证准确率。

## 项目结构

```
Cat_and_Dog Image_Classification_System/
├── config.py          # 全局超参数与路径配置
├── dataset.py         # 数据集加载、预处理与增强
├── model.py           # AlexNet 模型定义（支持预训练微调）
├── train.py           # 训练/验证循环 + 断点续训
├── evaluate.py        # 结果可视化（曲线/混淆矩阵/分类报告）
├── inference.py       # 单张图片推理工具
├── main.py            # 主入口，串联完整流程
├── README.md          # 项目说明文档
└── LICENSE            # MIT 许可证
```

## 环境要求

- Python >= 3.8
- PyTorch >= 1.12
- torchvision >= 0.13
- matplotlib, seaborn, scikit-learn, numpy, Pillow

```bash
conda activate cv
pip install torch torchvision matplotlib seaborn scikit-learn numpy pillow
```

## 快速开始

### 1. 准备数据集

将 Microsoft Cats vs Dogs 数据集解压到项目根目录下的 `PetImages/` 文件夹：

```
PetImages/
├── Cat/    # 猫的图片（~12500 张）
└── Dog/    # 狗的图片（~12500 张）
```

**数据集来源**：[Microsoft Download Center](https://www.microsoft.com/en-us/download/details.aspx?id=54765)
- 与 Kaggle Cats vs Dogs 竞赛数据同源，由微软研究院公开提供
- 点击页面中的 Download 按钮获取 `kagglecatsanddogs_3367a.zip`（约 800 MB）
- 无需登录权限即可下载

> 注意：数据集中有少量损坏图片（如 `Dog/11702.jpg`），程序会自动跳过。

### 2. 训练模型

```bash
python main.py
```

可选参数：

| 参数 | 说明 |
|------|------|
| `--resume` | 从上次中断处继续训练 |
| `--eval-only` | 仅评估已有模型，不训练 |

### 3. 单张图片推理

```bash
python inference.py "path/to/image.jpg"
```

## 训练结果

使用 ImageNet 预训练 AlexNet 微调，15 轮训练后达到：

| 指标 | 值 |
|------|-----|
| 最佳验证准确率 | **97.04%** |
| 最佳验证损失 | 0.0778 |
| 猫 F1-Score | 0.9703 |
| 狗 F1-Score | 0.9705 |

### 超参数配置

| 参数 | 值 |
|------|-----|
| 输入图像尺寸 | 227 x 227 |
| 批大小 (batch_size) | 64 |
| 训练轮次 (epochs) | 15 |
| 优化器 | SGD (momentum=0.9) |
| 初始学习率 | 1e-4 |
| 权重衰减 (weight_decay) | 1e-4 |
| 学习率策略 | StepLR (每 5 轮 x 0.1) |
| Dropout | 0.5 |
| 数据增强 | RandomRotation + ColorJitter + RandomErasing |
| 预训练权重 | ImageNet (IMAGENET1K_V1) |

## 输出文件

训练完成后自动生成以下文件：

```
├── checkpoints/
│   ├── best_alexnet.pth      # 最佳验证模型权重
│   └── latest_alexnet.pth    # 最新检查点（含优化器状态，用于断点续训）
├── logs/
│   └── training_log.json     # 完整训练日志
└── results/
    ├── loss_curve.png        # 训练/验证损失曲线
    ├── accuracy_curve.png    # 训练/验证准确率曲线
    └── confusion_matrix.png  # 混淆矩阵热力图
```

## 技术细节

- **模型架构**：AlexNet（BatchNorm 替代原始 LRN），使用 torchvision 内置实现
- **迁移学习策略**：加载 ImageNet 预训练卷积层权重，仅替换并重新训练最后一层全连接分类头（1000 -> 2 类）
- **数据增强**：RandomHorizontalFlip + RandomRotation(15°) + ColorJitter + RandomErasing(p=0.3)
- **容错处理**：自动检测并跳过数据集中的损坏图片
- **断点续训**：支持 `--resume` 参数从中断位置恢复训练

## License

本项目基于 [MIT License](./LICENSE) 开源。
