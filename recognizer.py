#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证码智能识别系统

功能流程：
1. 用户手动框选屏幕区域（鼠标拖动）
2. 截取指定区域图像
3. 使用多模态AI或规则引擎判断验证码类型
4. 根据类型调用对应识别接口
5. 控制台输出识别结果

多模态接口配置：
- 从 .env 文件读取 API 配置（如 Qwen API）
- 支持降级方案：基于图像特征的规则判断
"""

import os
import io
import sys
import json
import time
import base64
import re
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# Windows 终端编码修复
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# 导入依赖
try:
    import pyautogui
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from dotenv import load_dotenv
    import requests
except ImportError as e:
    print(f"缺少依赖: {e}")
    print("请安装依赖: pip install pyautogui opencv-python pillow python-dotenv requests pynput")
    sys.exit(1)

# 加载环境变量
load_dotenv()

# 导入验证码接口
from captcha_interfaces import (
    recognize_math_captcha,
    recognize_nine_grid_captcha,
    detect_slider_gap_by_ddddocr,
    recognize_ocr,
)

# 验证码类型定义
CAPTCHA_TYPES = {
    "math": {"name": "算术验证码", "func": recognize_math_captcha},
    "nine_grid": {"name": "九宫格验证码", "func": recognize_nine_grid_captcha},
    "slider": {"name": "滑块验证码", "func": detect_slider_gap_by_ddddocr},
    "ocr": {"name": "OCR文字验证码", "func": recognize_ocr},
}

# 临时文件目录
TEMP_DIR = os.path.join(os.path.dirname(__file__), "temp")
os.makedirs(TEMP_DIR, exist_ok=True)


class CaptchaRecognizer:
    """
    验证码识别器主类
    """

    def __init__(self):
        self.screenshot = None
        self.region = None
        self.captcha_type = None
        self.temp_image_path = None
        self.captcha_bbox = None

    def analyze_by_multimodal(self, image_path: str, attempt: int = 1) -> Optional[Dict]:
        """
        使用多模态AI分析验证码类型和边界框（通过Ollama本地API）
        
        参数：
            image_path: 图片路径
            attempt: 当前尝试次数
        
        返回：
            {"captcha_type": str, "bbox": list} 或 None
        """
        # 日志文件路径
        log_path = os.path.join(TEMP_DIR, "multimodal_debug.log")
        
        # 先初始化图片尺寸变量
        img_width, img_height = 0, 0
        
        def _log(status: str, detail: str = ""):
            """追加写入调试日志"""
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            basename = os.path.basename(image_path)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{timestamp}] [{basename}] [尝试{attempt}] [尺寸{img_width}×{img_height}] {status}\n")
                if detail:
                    f.write(f"{detail}\n")
                f.write("-" * 60 + "\n")
        
        # 从环境变量读取配置
        api_url = os.getenv("MULTIMODAL_API_URL", "http://localhost:11434/api/chat")
        model_name = os.getenv("MULTIMODAL_MODEL", "qwen2.5-vl:2b")
        
        print("🔍 正在调用本地多模态AI分析验证码类型...")
        print(f"   模型: {model_name}")
        print(f"   API: {api_url}")
        
        try:
            # 获取图片尺寸（移到前面，确保日志中能记录正确尺寸）
            try:
                from PIL import Image
                with Image.open(image_path) as img:
                    img_width, img_height = img.size
                    print(f"   图片尺寸: {img_width} × {img_height}")
            except Exception as e:
                print(f"   获取图片尺寸失败: {e}")
            
            # 读取图片并编码为 base64（不带前缀）
            with open(image_path, "rb") as f:
                image_base64 = base64.b64encode(f.read()).decode("utf-8")
            
            # 构建提示词
            prompt_text = (
                "你需要完成三项任务：1.判断验证码类别；2. 输出验证码在图片中的边界框坐标；3. 如果是九宫格验证码，识别需要点击的目标类型。 \n"
                "仅返回标准 JSON，禁止输出任何额外解释、文字说明。\n"
                "## 验证码识别"
                "验证码类型仅支持以下四类：\n"
                "math：算术验证码，包含数字与运算符号，其中数字有阿拉伯数字（如1）与中文数字（如“一”）2类，所以若图片中有计算符号，则可认为是math\n"
                "nine_grid：3×3 九宫格点选验证码，包含9个格子，每个格子中有不同的图案\n"
                "slider：滑动拼图验证码，存在缺口与滑块\n"
                "ocr：常规字母 / 数字文字验证码\n"
                "## 九宫格目标识别"
                "如果验证码类型是 nine_grid（九宫格），请识别需要点击的目标图案类型（如猫、狗、鸟、汽车、飞机、鱼、花朵等常见物体）。\n"
                "如果不是 nine_grid 类型，nine_grid_target 字段设为 null。\n"
                "## 坐标输出"
                f"请使用如下标准坐标：以图片左上角为原点，x轴向右，y轴向下；用像素的绝对坐标表示；满足约束：0 ≤ x1 < x2 ≤ {img_width}，0 ≤ y1 < y2 ≤ {img_height}。\n"
                "坐标选定只需框出验证码区域，无需包含其他元素（如文字、图标等）。\n"
                "## JSON 输出规范：\n"
                '{"bbox": [x1, y1, x2, y2], "captcha_type": "对应类型标识", "nine_grid_target": "目标类型或null"}'
            )
            
            # Ollama API 格式
            payload = {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt_text,
                        "images": [image_base64]
                    }
                ],
                "stream": False
            }
            
            headers = {
                "Content-Type": "application/json"
            }
            
            response = requests.post(api_url, json=payload, headers=headers, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            # Ollama 返回格式: {"message": {"content": "..."}}
            content = result.get("message", {}).get("content", "")
            
            # 解析 JSON 响应
            try:
                # 尝试提取 JSON 内容
                json_match = re.search(r'\{[^{}]*"bbox"[^{}]*"captcha_type"[^{}]*\}', content, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group())
                    captcha_type = parsed.get("captcha_type", "").strip().lower()
                    bbox = parsed.get("bbox", [])
                    nine_grid_target = parsed.get("nine_grid_target")
                    
                    # 处理 nine_grid_target，确保不是字符串 "null" 或空字符串
                    if nine_grid_target == "null" or nine_grid_target == "" or nine_grid_target is None:
                        nine_grid_target = None
                    else:
                        nine_grid_target = str(nine_grid_target).strip()
                    
                    # 验证类型
                    if captcha_type not in CAPTCHA_TYPES:
                        # 尝试匹配关键词
                        for type_key in CAPTCHA_TYPES.keys():
                            if type_key in captcha_type:
                                captcha_type = type_key
                                break
                    
                    if captcha_type in CAPTCHA_TYPES:
                        print(f"✅ 多模态AI识别结果: {CAPTCHA_TYPES[captcha_type]['name']}")
                        if bbox and len(bbox) == 4:
                            print(f"   边界框: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
                        if nine_grid_target:
                            print(f"   九宫格目标: {nine_grid_target}")
                        _log(f"成功 -> {captcha_type}", f"原始响应:\n{content}\n解析结果: {parsed}")
                        return {"captcha_type": captcha_type, "bbox": bbox, "nine_grid_target": nine_grid_target}
                    else:
                        print(f"⚠️  多模态AI返回未知类型: {captcha_type}")
                        _log("失败-未知类型", f"原始响应:\n{content}\n提取类型: {captcha_type}")
                        return None
                else:
                    # 没有找到 JSON，尝试直接提取类型关键词
                    captcha_type = content.strip().lower()
                    for type_key in CAPTCHA_TYPES.keys():
                        if type_key in captcha_type:
                            print(f"✅ 多模态AI识别结果: {CAPTCHA_TYPES[type_key]['name']}")
                            _log(f"成功(关键词匹配) -> {type_key}", f"原始响应:\n{content}")
                            return {"captcha_type": type_key, "bbox": None, "nine_grid_target": None}
                    print(f"⚠️  多模态AI返回无法解析的内容: {content[:100]}")
                    _log("失败-无法解析", f"原始响应(完整):\n{content}")
                    return None
            except json.JSONDecodeError:
                print(f"⚠️  JSON解析失败，原始响应: {content[:100]}")
                _log("失败-JSON解析错误", f"原始响应(完整):\n{content}")
                return None
                
        except requests.exceptions.ConnectionError:
            print("❌ 无法连接到Ollama服务，请确保Ollama已启动")
            print("   启动命令: ollama serve")
            _log("失败-连接错误", f"API地址: {api_url}\n异常: ConnectionError")
            return None
        except Exception as e:
            print(f"❌ 多模态API调用失败: {e}")
            _log("失败-异常", f"异常类型: {type(e).__name__}\n异常信息: {e}")
            return None

    def print_result(self, result: Dict):
        """
        打印识别结果
        """
        print("\n" + "=" * 60)
        print("【识别结果】")
        print("=" * 60)
        print(f"检测类型: {result.get('detected_type_name', '未知')}")
        
        # 打印边界框信息
        if result.get("captcha_bbox"):
            bbox = result["captcha_bbox"]
            print(f"验证码边界框: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
        
        print(f"识别成功: {result.get('success', False)}")
        
        if result.get("success"):
            # 根据不同类型打印结果
            if result.get("type_name") == "math_captcha":
                print(f"表达式: {result.get('expression', 'N/A')}")
                print(f"计算结果: {result.get('answer', 'N/A')}")
                print(f"平均置信度: {result.get('confidence', 0):.4f}")
            
            elif result.get("type_name") == "nine_grid":
                print(f"应点击格子: {result.get('answer', [])}")
                print(f"目标类别: {result.get('target_class', 'N/A')}")
                print(f"平均置信度: {result.get('confidence', 0):.4f}")
            
            elif result.get("type_name") == "slider_ddddocr":
                if result.get("answer"):
                    ans = result["answer"]
                    print(f"缺口中心坐标: ({ans['target_x']}, {ans['target_y']})")
                    print(f"缺口边界框: [{ans['box']['x1']}, {ans['box']['y1']}, {ans['box']['x2']}, {ans['box']['y2']}]")
            
            elif result.get("type_name") == "ocr":
                print(f"识别文字: {result.get('text', 'N/A')}")
        
        print(f"状态消息: {result.get('message', 'N/A')}")
        print("=" * 60)


def main():
    """
    主函数：从 images 目录读取图片并逐个识别
    """
    # 获取 images 目录下的所有图片文件
    images_dir = os.path.join(os.path.dirname(__file__), "images")
    
    if not os.path.exists(images_dir):
        print(f"❌ 目录不存在: {images_dir}")
        print("请创建 images 目录并放入验证码图片")
        return
    
    # 支持的图片格式
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif')
    
    # 获取所有图片文件
    image_files = []
    for file in os.listdir(images_dir):
        if file.lower().endswith(image_extensions):
            image_files.append(os.path.join(images_dir, file))
    
    if not image_files:
        print(f"❌ {images_dir} 目录下没有找到图片文件")
        return
    
    # 按文件名排序
    image_files.sort()
    
    print("\n" + "=" * 60)
    print("【验证码智能识别系统 - 批量模式】")
    print("=" * 60)
    print(f"找到 {len(image_files)} 张图片")
    for i, img_path in enumerate(image_files, 1):
        print(f"  {i}. {os.path.basename(img_path)}")
    print("=" * 60)
    
    recognizer = CaptchaRecognizer()
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"处理图片 {i}/{len(image_files)}: {os.path.basename(image_path)}")
        print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        
        # 设置图片路径
        recognizer.temp_image_path = image_path
        
        # 读取图片
        try:
            # 使用 PIL 读取图片，支持更多格式
            pil_image = Image.open(image_path)
            # 转换为 OpenCV 格式（BGR）
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            if image is None:
                print(f"❌ 无法读取图片: {image_path}")
                continue
            recognizer.screenshot = image
        except Exception as e:
            print(f"❌ 读取图片失败: {e}")
            continue
        
        # 分析验证码类型，多模态最多尝试3次
        multimodal_result = None
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            print(f"\n🔄 多模态识别尝试 {attempt}/{max_retries}...")
            multimodal_result = recognizer.analyze_by_multimodal(image_path, attempt=attempt)
            if multimodal_result is not None:
                break
            if attempt < max_retries:
                wait_sec = attempt + 1
                print(f"   等待 {wait_sec} 秒后重试...")
                time.sleep(wait_sec)
        
        # 如果多模态仍然失败，跳过当前图片
        if multimodal_result is None:
            print("\n❌ 多模态识别多次失败，跳过当前图片")
            continue
        
        captcha_type = multimodal_result.get("captcha_type")
        captcha_bbox = multimodal_result.get("bbox")
        
        recognizer.captcha_type = captcha_type
        recognizer.captcha_bbox = captcha_bbox
        
        # 调用对应识别接口
        print(f"\n📝 调用 {CAPTCHA_TYPES[captcha_type]['name']} 识别接口...")
        
        try:
            recognize_func = CAPTCHA_TYPES[captcha_type]["func"]
            
            if captcha_type == "nine_grid":
                result = recognize_func(
                    image_path=image_path,
                    target_class=None,
                    expected_count=None,
                    min_conf=0.5,
                    save_debug_cells=False
                )
            else:
                result = recognize_func(image_path)
            
            # 添加类型信息
            result["detected_type"] = captcha_type
            result["detected_type_name"] = CAPTCHA_TYPES[captcha_type]["name"]
            result["captcha_bbox"] = captcha_bbox
            
            # 打印结果
            recognizer.print_result(result)
            
        except Exception as e:
            print(f"❌ 识别失败: {e}")
        
        # 询问用户是否继续
        if i < len(image_files):
            while True:
                choice = input("\n继续处理下一张图片? (y/n): ").strip().lower()
                if choice in ['y', 'n']:
                    break
                print("请输入 y 或 n")
            
            if choice == 'n':
                print("\n用户退出")
                break
    
    print("\n" + "=" * 60)
    print("处理完成")
    print("=" * 60)


if __name__ == "__main__":
    main()