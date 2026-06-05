"""
猫狗图像分类系统 - 推理模块
支持对单张图片进行猫/狗分类预测
"""

import os

import torch
from PIL import Image

import config
from dataset import get_inference_transform
from model import build_model


def load_model_for_inference(device: str = None):
    """
    加载训练好的最佳模型用于推理

    Args:
        device: 运行设备，若为 None 则自动选择

    Returns:
        model: 已加载权重并设置为评估模式的模型实例
        device: 实际使用的设备
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    # 构建模型
    model = build_model(device=str(device))

    # 加载最佳模型权重
    if not os.path.exists(config.BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"未找到最佳模型文件: {config.BEST_MODEL_PATH}\n"
            "请先运行训练 (python main.py) 生成模型文件。"
        )

    model.load_state_dict(torch.load(config.BEST_MODEL_PATH, map_location=device))
    model.eval()

    print(f"\n模型已加载，准备就绪 (设备: {device})")

    return model, device


def predict_single_image(image_path: str, model=None, device=None):
    """
    对单张图片进行猫/狗预测

    Args:
        image_path: 图片文件路径
        model: 模型实例（若为 None 则自动加载）
        device: 运行设备（若为 None 则自动选择）

    Returns:
        result_dict: 包含预测结果的字典 {
            "predicted_class": 预测类别名 ("cat" / "dog"),
            "class_id": 类别编号 (0 / 1),
            "confidence": 置信度概率,
            "probabilities": 各类别原始概率 [p_cat, p_dog],
        }
    """
    # ---- 参数处理 ----
    auto_load_model = (model is None)
    if auto_load_model:
        model, device = load_model_for_inference(device)
    elif device is None:
        device = next(model.parameters()).device

    # ---- 检查图片是否存在 ----
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")

    # ---- 加载并预处理图片 ----
    transform = get_inference_transform()
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)   # [1, C, H, W]

    # ---- 推理 ----
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]      # [num_classes]
        predicted_class_id = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class_id].item()

    result = {
        "predicted_class": config.LABEL_MAP[predicted_class_id],
        "class_id": predicted_class_id,
        "confidence": confidence,
        "probabilities": probabilities.cpu().numpy().tolist(),
    }

    # ---- 打印结果 ----
    print("\n" + "=" * 40)
    print(f"图片: {os.path.basename(image_path)}")
    print("-" * 40)
    for class_name, prob in zip(config.CLASS_NAMES, result["probabilities"]):
        bar_len = int(prob * 30)
        bar = "#" * bar_len + "-" * (30 - bar_len)
        print(f"  {class_name:>5s}: |{bar}| {prob:.4f} ({prob*100:.2f}%)")
    print("-" * 40)
    print(f"  => 预测结果: **{result['predicted_class'].upper()}** "
          f"(置信度: {confidence:.4f}, {confidence*100:.2f}%)")
    print("=" * 40 + "\n")

    return result


# ==================== 命令行入口 ====================
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("=" * 50)
        print("猫狗图像分类 - 单张图片推理工具")
        print("=" * 50)
        print("\n用法:")
        print("  python inference.py <图片路径>")
        print("\n示例:")
        print('  python inference.py "test_cat.jpg"')
        print('  python inference.py "data/dog_sample.png"')
        print("\n说明:")
        print("  需要先完成训练，确保 checkpoints/best_alexnet.pth 存在")
        print("=" * 50)
        sys.exit(1)

    image_path = sys.argv[1]
    try:
        predict_single_image(image_path)
    except Exception as e:
        print(f"[错误] 推理失败: {e}")
        import traceback
        traceback.print_exc()
