#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证码识别可视化 Web 后端。

仅作为薄包装层，调用 captcha_interfaces.py 中已有的 4 个识别接口：
    - recognize_math_captcha
    - recognize_nine_grid_captcha
    - detect_slider_gap_by_ddddocr
    - recognize_ocr
"""

import io
import os
import sys
import uuid
import shutil
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory, send_file

# 将项目根目录加入 sys.path 以便导入 captcha_interfaces / recognizer
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_BASE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 动态拦截 io.TextIOWrapper 的析构与 close 方法。
# 既然 Python 内部的 TextIOWrapper C 实现在 close 时会关闭它的 buffer，
# 我们在导入 captcha_interfaces 和 recognizer 之前，动态猴子补丁替换掉 io.TextIOWrapper
# 使得任何新创建的 TextIOWrapper 绝对不能在 C 层或析构时关闭底层 buffer。
_orig_TextIOWrapper = io.TextIOWrapper

class SafeTextIOWrapper(_orig_TextIOWrapper):
    def close(self):
        try:
            self.flush()
        except Exception:
            pass
    def __del__(self):
        # 显式分离底层 buffer，从而阻止 C 析构时去 close 底层 fd
        try:
            self.detach()
        except Exception:
            pass

io.TextIOWrapper = SafeTextIOWrapper

from captcha_interfaces import (  # noqa: E402
    recognize_math_captcha,
    recognize_nine_grid_captcha,
    detect_slider_gap_by_ddddocr,
    recognize_ocr,
    _load_yolo_recognizer,
    DEFAULT_NINE_GRID_MODEL_PATH,
)

# 使用 recognizer.py 中的多模态分类器（本地 Ollama API）
from recognizer import CaptchaRecognizer, CAPTCHA_TYPES  # noqa: E402

# 导入完成后，立即恢复正常的 TextIOWrapper 避免影响其他第三方库（如 Flask/werkzeug）
io.TextIOWrapper = _orig_TextIOWrapper

# 全局共享一个分类器实例（内部仅缓存配置，开销可忽略）
_MULTIMODAL = CaptchaRecognizer()

# 上传图片存储目录
UPLOAD_DIR = os.path.join(_BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 每个会话使用独立子目录，便于切换
SESSION_DIR = os.path.join(UPLOAD_DIR, "session")
os.makedirs(SESSION_DIR, exist_ok=True)

app = Flask(__name__, static_folder=os.path.join(_BASE_DIR, "static"), static_url_path="")


# ---------------------------------------------------------------------------
# 前端静态资源
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


# ---------------------------------------------------------------------------
# 接口：清空并批量上传图片
# ---------------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def upload():
    """
    批量上传图片。
    前端用 multipart/form-data，字段名 files，支持多文件。
    每次上传会清空已有会话目录。
    """
    # 清空旧会话
    for name in os.listdir(SESSION_DIR):
        try:
            os.remove(os.path.join(SESSION_DIR, name))
        except OSError:
            pass

    files = request.files.getlist("files")
    saved = []
    for f in files:
        if not f or not f.filename:
            continue
        # 仅保留基础名，去掉路径分隔符
        base = os.path.basename(f.filename.replace("\\", "/"))
        # 为避免重名，加 uuid 前缀
        safe_name = f"{uuid.uuid4().hex[:8]}_{base}"
        save_path = os.path.join(SESSION_DIR, safe_name)
        f.save(save_path)
        saved.append({"id": safe_name, "name": base})

    # 按文件名排序，保证翻页顺序稳定
    saved.sort(key=lambda x: x["name"])
    return jsonify({"success": True, "images": saved, "count": len(saved)})


# ---------------------------------------------------------------------------
# 接口：返回上传的原图
# ---------------------------------------------------------------------------
@app.route("/api/image/<image_id>")
def get_image(image_id):
    """返回会话目录下的原始图片。"""
    safe = os.path.basename(image_id)
    path = os.path.join(SESSION_DIR, safe)
    if not os.path.exists(path):
        return jsonify({"success": False, "message": "image not found"}), 404
    return send_file(path)


# ---------------------------------------------------------------------------
# 接口：获取九宫格模型支持的类别列表（用于前端下拉框）
# ---------------------------------------------------------------------------
@app.route("/api/nine_grid_classes")
def nine_grid_classes():
    """
    直接读取 NineGridYoloRecognizer 内部 YOLO 模型的类别名。
    """
    try:
        recognizer = _load_yolo_recognizer(
            "nine_grid", "NineGridYoloRecognizer", DEFAULT_NINE_GRID_MODEL_PATH
        )
        names = recognizer.model.names
        # names 可能是 dict {idx: name} 或 list
        if isinstance(names, dict):
            class_list = [names[k] for k in sorted(names.keys())]
        else:
            class_list = list(names)
        return jsonify({"success": True, "classes": class_list})
    except Exception as e:
        return jsonify({"success": False, "message": str(e), "classes": []})


# ---------------------------------------------------------------------------
# 类型推断：调用 recognizer.py 的本地多模态 API
# ---------------------------------------------------------------------------
def _fallback_detect_type(image_path: str) -> str:
    """多模态失败时的兜底规则：基于宽高比的简单判断。"""
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            w, h = im.size
    except Exception:
        return "ocr"
    if h == 0:
        return "ocr"
    ratio = w / h
    if ratio >= 2.2:
        return "slider"
    if 0.8 <= ratio <= 1.25 and min(w, h) >= 200:
        return "nine_grid"
    if h <= 80:
        return "ocr"
    return "math"


def _detect_type_by_multimodal(image_path: str, max_retries: int = 3):
    """
    复用 recognizer.CaptchaRecognizer.analyze_by_multimodal()，
    最多重试 max_retries 次，全部失败则返回 fallback 类型。

    返回 (captcha_type, bbox, source)
        - source = "multimodal" / "fallback"
    """
    for attempt in range(1, max_retries + 1):
        result = _MULTIMODAL.analyze_by_multimodal(image_path, attempt=attempt)
        if result is not None:
            return (
                result.get("captcha_type"),
                result.get("bbox"),
                "multimodal",
            )
    return _fallback_detect_type(image_path), None, "fallback"


def _run_recognize(image_path, captcha_type, target_class=None, expected_count=None):
    """根据类型调用对应 recognizer，并为 nine_grid 计算 highlight_cells。"""
    if captcha_type == "ocr":
        return recognize_ocr(image_path)
    if captcha_type == "math":
        return recognize_math_captcha(image_path)
    if captcha_type == "slider":
        return detect_slider_gap_by_ddddocr(image_path)
    if captcha_type == "nine_grid":
        result = recognize_nine_grid_captcha(
            image_path=image_path,
            target_class=target_class,
            expected_count=expected_count,
        )
        if target_class:
            highlight = []
            for cell in result.get("cell_predictions", []):
                probs = cell.get("probs", {})
                tgt_prob = 0.0
                for k, v in probs.items():
                    if k.lower() == target_class.lower():
                        tgt_prob = v
                        break
                if tgt_prob >= 0.9:
                    highlight.append({"cell_id": cell["cell_id"], "prob": tgt_prob})
            result["highlight_cells"] = highlight
        return result
    return {"success": False, "message": f"未知类型: {captcha_type}"}


# ---------------------------------------------------------------------------
# 接口：自动识别单张图片
# ---------------------------------------------------------------------------
@app.route("/api/recognize", methods=["POST"])
def recognize():
    """
    自动识别单张图片。
    请求体 JSON：
        {
            "image_id": "xxx.png",
            "target_class": "cat"      # 可选，仅 nine_grid 生效
        }
    """
    data = request.get_json(silent=True) or {}
    image_id = data.get("image_id")
    if not image_id:
        return jsonify({"success": False, "message": "缺少 image_id"}), 400

    safe = os.path.basename(image_id)
    image_path = os.path.join(SESSION_DIR, safe)
    if not os.path.exists(image_path):
        return jsonify({"success": False, "message": "图片不存在"}), 404

    # 1. 自动判定类型（通过多模态 AI）
    captcha_type, bbox, source = _detect_type_by_multimodal(image_path)
    target_class = data.get("target_class") or None

    # 2. 调用唯一的识别逻辑
    result = _run_recognize(
        image_path,
        captcha_type,
        target_class=target_class,
        expected_count=None,
    )

    # 3. 提取类别候选：直接从本次返回结果中的 cell_predictions 获取
    detected_classes = []
    if captcha_type == "nine_grid" and result:
        classes_set = set()
        for cell in result.get("cell_predictions", []):
            probs = cell.get("probs", {})
            for cls_name, prob_val in probs.items():
                if prob_val > 0.1:  # 仅收集置信度 > 10% 的类别名
                    classes_set.add(cls_name)
        detected_classes = sorted(list(classes_set))

    # 4. 根据置信度 > 90% 过滤出高亮格子作为最终选择结果
    highlight_cells = []
    if captcha_type == "nine_grid" and target_class:
        for cell in result.get("cell_predictions", []):
            probs = cell.get("probs", {})
            tgt_prob = 0.0
            for k, v in probs.items():
                if k.lower() == target_class.lower():
                    tgt_prob = v
                    break
            if tgt_prob >= 0.9:
                highlight_cells.append({
                    "cell_id": cell["cell_id"],
                    "prob": tgt_prob
                })
        result["highlight_cells"] = highlight_cells

    return jsonify({
        "success": True,
        "type": captcha_type,
        "type_source": source,
        "bbox": bbox,
        "detected_classes": detected_classes,
        "result": result,
    })


if __name__ == "__main__":
    # 关闭 reloader，避免 YOLO 模型重复加载
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
