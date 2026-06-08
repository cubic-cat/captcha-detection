#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证码统一接口层

本脚本仅暴露 4 类验证码识别的对外接口函数：
1. 算术/公式验证码识别（math_demo）
2. 九宫格验证码识别（nine_grid_real）
3. 滑块验证码缺口定位（slider / ddddocr）
4. OCR 文字识别（ddddocr）

所有接口均通过中文注释说明参数与返回值，返回统一格式的 dict，便于业务端集成。
"""

import io
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

# Windows 终端默认编码修复，避免中文日志乱码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ---------------------------------------------------------------------------
# 公共常量：各模块默认模型路径（相对于项目根目录）
# ---------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MATH_MODEL_PATH = os.path.join(
    _BASE_DIR, "captcha_math", "models", "math_detect", "weights", "best.pt"
)
DEFAULT_NINE_GRID_MODEL_PATH = os.path.join(
    _BASE_DIR,
    "captcha_nine_grid",
    "models",
    "nine_grid_real_cls",
    "weights",
    "best.pt",
)
DEFAULT_SLIDER_MODEL_PATH = os.path.join(
    _BASE_DIR, "captcha_slider", "models", "slider_detect", "weights", "best.pt"
)

# 各子模块入口脚本位置（用于 importlib 动态加载，避免污染 sys.path）
_MODULE_FILES = {
    "math": os.path.join(_BASE_DIR, "captcha_math", "math_yolo.py"),
    "nine_grid": os.path.join(
        _BASE_DIR, "captcha_nine_grid", "nine_grid_yolo.py"
    ),
    "slider": os.path.join(_BASE_DIR, "captcha_slider", "slider_yolo.py"),
}

# YOLO 识别器实例缓存：key=(class_name, model_path)，避免重复加载模型
_MODEL_CACHE: Dict[tuple, object] = {}

# ddddocr 实例缓存，避免每次调用都重新初始化
_DDDD_OCR_INSTANCE = None
_DDDD_DET_INSTANCE = None

__all__ = [
    "recognize_math_captcha",
    "recognize_nine_grid_captcha",
    "detect_slider_gap_by_ddddocr",
    "recognize_ocr",
]


def _load_yolo_recognizer(module_key: str, class_name: str, model_path: str):
    """
    通过 importlib 动态加载子模块并实例化对应的 YOLO 识别器。

    参数：
        module_key: 子模块标识，取值为 "math" / "nine_grid" / "slider"
        class_name: 识别器类名，例如 "MathYoloRecognizer"
        model_path: YOLO 模型权重文件路径

    返回：
        已实例化的识别器对象
    """
    cache_key = (class_name, model_path)
    if cache_key not in _MODEL_CACHE:
        file_path = _MODULE_FILES[module_key]
        module_name = os.path.splitext(os.path.basename(file_path))[0]
        # 使用 importlib 动态加载，避免把子目录加入 sys.path，减少命名冲突
        import importlib.util

        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls = getattr(module, class_name)
        _MODEL_CACHE[cache_key] = cls(model_path)
    return _MODEL_CACHE[cache_key]


# ---------------------------------------------------------------------------
# 接口 1：算术/公式验证码识别
# ---------------------------------------------------------------------------
def recognize_math_captcha(
    image_path: Union[str, Path],
    model_path: str = DEFAULT_MATH_MODEL_PATH,
) -> Dict:
    """
    算术验证码识别接口（math_demo）。

    支持识别以下形式的表达式：
        - 阿拉伯数字：12+3、8x15、23-9
        - 中文单数字：三+五、七x二、九-四

    参数：
        image_path: 验证码图片路径（str 或 Path）
        model_path: YOLO 检测模型路径，默认使用 math_demo 下训练好的 best.pt

    返回：
        dict，统一格式如下：
        {
            "type_id": 19,
            "type_name": "math_captcha",
            "success": bool,              # 识别是否成功
            "expression": str | None,     # 识别出的表达式，例如 "12+3"
            "answer": int | None,         # 计算结果，例如 15
            "confidence": float,          # 平均置信度
            "detections": list,           # 检测框详情
            "message": str                # 状态描述
        }
    """
    recognizer = _load_yolo_recognizer("math", "MathYoloRecognizer", model_path)
    return recognizer.recognize(str(image_path))


# ---------------------------------------------------------------------------
# 接口 2：九宫格验证码识别
# ---------------------------------------------------------------------------
def recognize_nine_grid_captcha(
    image_path: Union[str, Path],
    target_class: Optional[str] = None,
    expected_count: Optional[int] = None,
    grid_bbox: Optional[List[int]] = None,
    min_conf: float = 0.5,
    save_debug_cells: bool = False,
    model_path: str = DEFAULT_NINE_GRID_MODEL_PATH,
) -> Dict:
    """
    九宫格验证码识别接口（nine_grid_real）。

    支持三种决策模式：
        1. target_class + expected_count：已知目标类别和数量，选目标概率最高的 top-k 个格子。
        2. target_class：仅知目标类别，按置信度阈值筛选格子。
        3. 不指定 target_class：自动寻找出现次数 >=3 的重复类别。

    参数：
        image_path: 九宫格图片路径（str 或 Path）
        target_class: 目标类别名称，例如 "horse"、"car"
        expected_count: 目标类别预计出现的格子数量，例如 3
        grid_bbox: 九宫格区域坐标 [x1, y1, x2, y2]，None 表示整张图都是九宫格
        min_conf: 没有 expected_count 时采用的最低置信度阈值
        save_debug_cells: 是否保存切分出的 9 个小格到 outputs_yolo/ 目录，便于调试
        model_path: YOLO 分类模型路径，默认使用 nine_grid_real 下训练好的 best.pt

    返回：
        dict，统一格式如下：
        {
            "type_id": 10,
            "type_name": "nine_grid",
            "success": bool,
            "answer": List[int],              # 应点击的格子编号列表，例如 [1, 2, 6]
            "confidence": float,
            "target_class": str | None,
            "expected_count": int | None,
            "decision_mode": str,             # "target_class" / "repeated_class"
            "grid_bbox": List[int] | None,
            "cell_predictions": list,         # 每个格子的分类结果详情
            "message": str
        }
    """
    recognizer = _load_yolo_recognizer(
        "nine_grid", "NineGridYoloRecognizer", model_path
    )
    return recognizer.recognize(
        image_path=str(image_path),
        target_class=target_class,
        expected_count=expected_count,
        grid_bbox=grid_bbox,
        min_conf=min_conf,
        save_debug_cells=save_debug_cells,
    )

# ---------------------------------------------------------------------------
# 接口 3：ddddocr 相关接口（OCR 文字识别 + 滑块缺口检测）
# ---------------------------------------------------------------------------
def _image_to_bytes(image: Union[str, Path, bytes]) -> bytes:
    """
    辅助函数：将图片路径或二进制数据统一转换为 bytes。

    参数：
        image: 图片路径（str / Path）或图片二进制数据（bytes）

    返回：
        图片二进制数据
    """
    if isinstance(image, (str, Path)):
        with open(image, "rb") as f:
            return f.read()
    return image


def recognize_ocr(image: Union[str, Path, bytes]) -> Dict:
    """
    OCR 文字识别接口（基于 ddddocr）。

    适用于：
        - 普通文字验证码
        - 数字、字母、简单公式等场景

    参数：
        image: 待识别图片路径（str / Path）或图片二进制数据（bytes）

    返回：
        dict，统一格式如下：
        {
            "type_id": 21,
            "type_name": "ocr",
            "success": bool,
            "text": str,              # 识别出的文字结果
            "message": str
        }
    """
    global _DDDD_OCR_INSTANCE

    try:
        import ddddocr
    except ImportError:
        return {
            "type_id": 21,
            "type_name": "ocr",
            "success": False,
            "text": None,
            "message": "缺少依赖：请安装 pip install ddddocr",
        }

    try:
        image_bytes = _image_to_bytes(image)
        if _DDDD_OCR_INSTANCE is None:
            _DDDD_OCR_INSTANCE = ddddocr.DdddOcr(show_ad=False)
        text = _DDDD_OCR_INSTANCE.classification(image_bytes)
        return {
            "type_id": 21,
            "type_name": "ocr",
            "success": True,
            "text": text,
            "message": "ocr recognized",
        }
    except Exception as e:
        return {
            "type_id": 21,
            "type_name": "ocr",
            "success": False,
            "text": None,
            "message": f"ocr failed: {e}",
        }


def detect_slider_gap_by_ddddocr(image: Union[str, Path, bytes]) -> Dict:
    """
    滑块验证码缺口检测接口（基于 ddddocr 检测模式）。

    说明：
        - 与 YOLO 版滑块接口相比，ddddocr 版不需要本地 .pt 模型文件，
          依赖 ddddocr 内置的 ONNX 检测模型。
        - 默认返回检测到的第一个边界框作为缺口位置。

    参数：
        image: 待检测图片路径（str / Path）或图片二进制数据（bytes）

    返回：
        dict，统一格式如下：
        {
            "type_id": 1,
            "type_name": "slider_ddddocr",
            "success": bool,
            "answer": {
                "target_x": int,
                "target_y": int,
                "box": {
                    "x1": int,
                    "y1": int,
                    "x2": int,
                    "y2": int
                }
            } | None,
            "confidence": float | None,
            "message": str
        }
    """
    global _DDDD_DET_INSTANCE

    try:
        import ddddocr
    except ImportError:
        return {
            "type_id": 1,
            "type_name": "slider_ddddocr",
            "success": False,
            "answer": None,
            "confidence": None,
            "message": "缺少依赖：请安装 pip install ddddocr",
        }

    try:
        image_bytes = _image_to_bytes(image)
        if _DDDD_DET_INSTANCE is None:
            _DDDD_DET_INSTANCE = ddddocr.DdddOcr(show_ad=False, det=True)
        boxes = _DDDD_DET_INSTANCE.detection(image_bytes)

        if not boxes or len(boxes) == 0:
            return {
                "type_id": 1,
                "type_name": "slider_ddddocr",
                "success": False,
                "answer": None,
                "confidence": None,
                "message": "未检测到滑块缺口",
            }

        x1, y1, x2, y2 = boxes[0]
        target_x = int((x1 + x2) / 2)
        target_y = int((y1 + y2) / 2)

        return {
            "type_id": 1,
            "type_name": "slider_ddddocr",
            "success": True,
            "answer": {
                "target_x": target_x,
                "target_y": target_y,
                "box": {
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                },
            },
            "confidence": None,
            "message": "gap detected by ddddocr",
        }
    except Exception as e:
        return {
            "type_id": 1,
            "type_name": "slider_ddddocr",
            "success": False,
            "answer": None,
            "confidence": None,
            "message": f"ddddocr slider detection failed: {e}",
        }
