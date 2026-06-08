#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证码识别示例脚本

使用 captcha_interfaces.py 中的 4 类接口进行验证码识别演示：
1. 算术/公式验证码识别
2. 九宫格验证码识别
3. 滑块验证码缺口定位（YOLO 版）
4. OCR 文字识别 / 滑块缺口检测（ddddocr 版）

使用方法：
    python captcha_detection.py
"""

import os
from captcha_interfaces import (
    recognize_math_captcha,
    recognize_nine_grid_captcha,
    detect_slider_gap_by_ddddocr,
    recognize_ocr,
)

# ============================================================================
# 请在此处填写测试图片路径（相对于项目根目录或绝对路径）
# ============================================================================

# 1. 算术验证码图片路径
MATH_IMAGE_PATH = "captcha_math/test_images/math_001.jpg"  # 例如: "captcha_math/test_images/math_001.jpg"

# 2. 九宫格验证码图片路径
NINE_GRID_IMAGE_PATH = "./captcha_nine_grid/test_images_real/nine_grid_real_004.jpg"  # 例如: "test_images/nine_grid_001.jpg"

# 3. 滑块验证码图片路径（ddddocr 版）
SLIDER_IMAGE_PATH = "./captcha_slider/dataset/image/0000.png"  # 例如: "test_images/slider_001.jpg"

# 4. OCR 文字验证码图片路径
OCR_IMAGE_PATH = "./captcha_ocr/images/0000_ONBV.png"  # 例如: "test_images/ocr_001.jpg"

# ============================================================================
# 示例函数
# ============================================================================


def demo_math_captcha(image_path: str):
    """
    示例 1：算术验证码识别

    支持识别：
        - 阿拉伯数字表达式：12+3、8x15、23-9
        - 中文单数字表达式：三+五、七x二、九-四
    """

    if not image_path or not os.path.exists(image_path):
        print("[算术验证码] 图片路径未设置或文件不存在")
        return

    print("\n" + "=" * 60)
    print("【算术验证码识别】")
    print("=" * 60)
    print(f"图片路径: {image_path}")

    result = recognize_math_captcha(image_path)

    print(f"识别成功: {result['success']}")
    print(f"表达式: {result.get('expression', 'N/A')}")
    print(f"计算结果: {result.get('answer', 'N/A')}")
    print(f"平均置信度: {result.get('confidence', 0):.4f}")
    print(f"检测详情: {len(result.get('detections', []))} 个字符")
    print(f"状态消息: {result['message']}")

    # 打印每个检测框的详细信息
    for det in result.get('detections', []):
        print(
            f"  - {det['token']}: 置信度 {det['confidence']:.4f}, "
            f"位置 [{det['box']['x1']}, {det['box']['y1']}, {det['box']['x2']}, {det['box']['y2']}]"
        )

def demo_nine_grid_captcha(image_path: str):
    """
    示例 2：九宫格验证码识别

    支持三种决策模式：
        1. 已知目标类别和数量：选目标概率最高的 top-k 个格子
        2. 仅知目标类别：按置信度阈值筛选格子
        3. 不指定目标类别：自动寻找出现次数 >=3 的重复类别
    """
    if not image_path or not os.path.exists(image_path):
        print("[九宫格验证码] 图片路径未设置或文件不存在")
        return

    print("\n" + "=" * 60)
    print("【九宫格验证码识别】")
    print("=" * 60)
    print(f"图片路径: {image_path}")

    # 示例：不指定目标类别，自动寻找重复出现的类别
    result = recognize_nine_grid_captcha(
        image_path=image_path,
        target_class=None,  # 不指定目标类别，自动寻找重复类别
        expected_count=None,
        min_conf=0.5,
        save_debug_cells=False,  # 设置为 True 可保存切分的格子图片
    )

    print(f"识别成功: {result['success']}")
    print(f"应点击格子: {result.get('answer', [])}")
    print(f"目标类别: {result.get('target_class', 'N/A')}")
    print(f"决策模式: {result.get('decision_mode', 'N/A')}")
    print(f"平均置信度: {result.get('confidence', 0):.4f}")
    print(f"状态消息: {result['message']}")

    # 打印每个格子的分类结果
    for cell in result.get("cell_predictions", []):
        print(
            f"  - 格子 {cell['cell_id']}: "
            f"预测类别 {cell['class']}, "
            f"置信度 {cell['confidence']:.4f}"
        )

def demo_slider_captcha_ddddocr(image_path: str):
    """
    示例 3：滑块验证码缺口检测（ddddocr 版）

    不需要本地模型文件，使用 ddddocr 内置的 ONNX 检测模型
    """
    if not image_path or not os.path.exists(image_path):
        print("[滑块验证码-ddddocr] 图片路径未设置或文件不存在")
        return

    print("\n" + "=" * 60)
    print("【滑块验证码缺口检测 - ddddocr 版】")
    print("=" * 60)
    print(f"图片路径: {image_path}")

    result = detect_slider_gap_by_ddddocr(image_path)

    print(f"识别成功: {result['success']}")
    if result.get("answer"):
        ans = result["answer"]
        print(f"缺口中心坐标: ({ans['target_x']}, {ans['target_y']})")
        print(
            f"缺口边界框: "
            f"[{ans['box']['x1']}, {ans['box']['y1']}, {ans['box']['x2']}, {ans['box']['y2']}]"
        )
    print(f"状态消息: {result['message']}")


def demo_ocr(image_path: str):
    """
    示例 4：OCR 文字识别（ddddocr 版）

    适用于普通文字验证码、数字、字母、简单公式等
    """
    if not image_path or not os.path.exists(image_path):
        print("[OCR 文字识别] 图片路径未设置或文件不存在")
        return

    print("\n" + "=" * 60)
    print("【OCR 文字识别】")
    print("=" * 60)
    print(f"图片路径: {image_path}")

    result = recognize_ocr(image_path)

    print(f"识别成功: {result['success']}")
    print(f"识别文字: {result.get('text', 'N/A')}")
    print(f"状态消息: {result['message']}")


# ============================================================================
# 主函数
# ============================================================================


def main():
    """运行所有示例"""
    print("\n" + "#" * 60)
    print("# 验证码识别示例演示")
    print("#" * 60)

    # 1. 算术验证码识别
    # demo_math_captcha(MATH_IMAGE_PATH)

    # 2. 九宫格验证码识别
    # demo_nine_grid_captcha(NINE_GRID_IMAGE_PATH)

    # 1. 滑块验证码缺口检测（ddddocr 版）
    demo_slider_captcha_ddddocr(SLIDER_IMAGE_PATH)

    # 4. OCR 文字识别
    #demo_ocr(OCR_IMAGE_PATH)

    print("\n" + "#" * 60)
    print("# 演示结束")
    print("#" * 60)


if __name__ == "__main__":
    main()