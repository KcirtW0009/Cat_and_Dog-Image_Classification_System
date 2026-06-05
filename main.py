"""
猫狗图像分类系统 (基于 AlexNet) - 主入口
=====================================
串联数据加载 -> 模型搭建 -> 训练验证 -> 结果分析 的完整流程

用法:
    # 完整训练流程
    python main.py

    # 断点续训（从上次中断处继续）
    python main.py --resume

    # 仅评估（跳过训练）
    python main.py --eval-only
"""

import argparse
import torch

import config
from dataset import load_dataset
from model import build_model
from train import TrainingLogger, train_model
from evaluate import evaluate_and_analyze


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="猫狗图像分类系统 (AlexNet)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                  # 完整训练 + 评估
  python main.py --resume         # 断点续训
  python main.py --eval-only      # 跳过训练，仅用已有模型做最终评估
        """,
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从断点继续训练（加载已有模型和日志）",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="仅执行评估（需已存在 best_alexnet.pth）",
    )
    return parser.parse_args()


def main():
    """主函数：串联完整流程"""

    args = parse_args()

    print("=" * 60)
    print("  猫狗图像分类系统 (AlexNet - 迁移学习版)")
    print("=" * 60)
    print(f"  输入尺寸:     {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
    print(f"  批大小:       {config.BATCH_SIZE}")
    print(f"  训练轮次:     {config.NUM_EPOCHS}")
    print(f"  初始学习率:   {config.LEARNING_RATE}")
    print(f"  预训练权重:   {'ImageNet (迁移学习)' if config.USE_PRETRAINED else '无 (从头训练)'}")
    print(f"  数据增强:     Rotation + ColorJitter + RandomErasing")
    print(f"  数据集:       Microsoft Cats vs Dogs (本地 PetImages, 验证占比 {config.VAL_RATIO*100:.0f}%)")
    print("=" * 60)

    # ==================== 设备选择 ====================
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("\n[提示] CUDA 不可用，将使用 CPU 训练（速度较慢）")

    # ==================== 数据加载 ====================
    print("\n[1/4] 加载数据集...")
    train_loader, val_loader = load_dataset()

    # ==================== 模型构建 ====================
    print("\n[2/4] 构建 AlexNet 模型...")
    model = build_model(device=str(device), pretrained=config.USE_PRETRAINED)

    # ==================== 训练或仅评估 ====================
    logger = TrainingLogger()

    if args.eval_only:
        # ---- 仅评估模式 ----
        print("\n[3/4] [跳过] 使用已有模型进行评估...")
        if logger.load():
            history = logger.history
        else:
            print("[错误] 未找到训练日志文件，无法进行评估。请先运行完整训练。")
            return

    else:
        # ---- 完整训练或断点续训 ----
        mode_str = "断点续训" if args.resume else "从头训练"
        print(f"\n[3/4] 开始{mode_str}...")
        logger = train_model(model, train_loader, val_loader, resume=args.resume)
        history = logger.history

    # ==================== 结果分析与可视化 ====================
    print("\n[4/4] 结果分析与可视化...")
    final_acc = evaluate_and_analyze(model, val_loader, str(device), history)

    # ==================== 完成 ====================
    print("\n" + "=" * 60)
    print("  全部流程完成!")
    print("=" * 60)
    print(f"\n输出文件:")
    print(f"  最佳模型权重:   {config.BEST_MODEL_PATH}")
    print(f"  最新检查点:     {config.LATEST_MODEL_PATH}")
    print(f"  训练日志:       {config.TRAIN_LOG_PATH}")
    print(f"  结果图表目录:   {config.RESULT_DIR}/")
    print(f"\n推理使用:")
    print(f'  python inference.py "<图片路径>"')
    print("=" * 60)


if __name__ == "__main__":
    main()
