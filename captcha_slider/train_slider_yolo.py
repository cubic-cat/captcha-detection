#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
滑块验证码 YOLO 模型训练脚本

用于训练滑块验证码的缺口检测模型
"""

from pathlib import Path
from ultralytics import YOLO


def main():
    # 获取当前脚本所在目录
    base_dir = Path(__file__).resolve().parent

    # 数据集目录
    dataset_dir = base_dir / "datasets" / "slider_detect"
    data_yaml = dataset_dir / "data.yaml"
    
    # 模型输出目录
    model_output_dir = base_dir / "models"
    
    # 预训练模型路径
    pretrained_model = base_dir / "models" / "yolov8n.pt"

    print("=" * 60)
    print("滑块验证码 YOLO 模型训练")
    print("=" * 60)
    print(f"项目根目录: {base_dir}")
    print(f"数据集目录: {dataset_dir}")
    print(f"data.yaml 路径: {data_yaml}")
    print(f"预训练模型: {pretrained_model}")
    print(f"模型输出目录: {model_output_dir}")
    print("=" * 60)

    # 检查数据集配置文件是否存在
    if not data_yaml.exists():
        print(f"❌ 错误：找不到 data.yaml 文件")
        print(f"   期望路径: {data_yaml}")
        print("   请先运行数据集生成脚本或手动创建数据集配置文件")
        return

    # 检查预训练模型是否存在
    if not pretrained_model.exists():
        print(f"❌ 错误：找不到预训练模型文件")
        print(f"   期望路径: {pretrained_model}")
        return

    print("\n📦 开始加载 YOLO 检测模型...")
    model = YOLO(str(pretrained_model))

    print("\n🚀 开始训练滑块验证码缺口检测模型...")
    print(f"   训练轮数: 50")
    print(f"   图片尺寸: 640")
    print(f"   批次大小: 16")
    print("=" * 60)

    # 开始训练
    model.train(
        data=str(data_yaml),
        epochs=50,           # 训练轮数
        imgsz=640,           # 输入图片尺寸 (滑块验证码通常较大)
        batch=16,            # 批次大小
        device=0,            # 使用 GPU (如果可用)
        workers=0,           # 数据加载线程数 (Windows 设为 0 避免多进程问题)
        project=str(model_output_dir),
        name="slider_detect",
        exist_ok=True,       # 允许覆盖已有结果
        patience=10,         # 早停耐心值
        save=True,           # 保存训练过程中的检查点
        plots=True,          # 生成训练曲线图
    )

    # 最佳模型路径
    best_model_path = model_output_dir / "slider_detect" / "weights" / "best.pt"

    print("\n" + "=" * 60)
    print("✅ 训练完成！")
    print("=" * 60)
    print(f"最佳模型位置: {best_model_path}")

    if best_model_path.exists():
        print("✅ best.pt 已成功生成！")
    else:
        print("⚠️  警告：没有找到 best.pt，请检查训练过程。")
    
    print("=" * 60)


if __name__ == "__main__":
    main()