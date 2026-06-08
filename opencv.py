#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证码类型识别规则引擎（基于 OpenCV）

功能：
1. 使用 OpenCV 进行图像分析
2. 支持灰度图展示中间过程
3. 根据图像特征判断验证码类型
"""

import cv2
import numpy as np
from typing import Optional


def analyze_captcha_type_by_rules(image: np.ndarray, show_intermediate: bool = False) -> str:
    """
    基于规则的验证码类型判断（降级方案）
    
    参数：
        image: OpenCV 图像数组（BGR格式）
        show_intermediate: 是否展示中间过程（灰度图、边缘检测等）
    
    返回：
        验证码类型: "math" | "nine_grid" | "slider" | "ocr"
    """
    print("🔍 使用规则引擎分析验证码类型...")
    
    height, width = image.shape[:2]
    aspect_ratio = width / height
    
    # 转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 展示灰度图
    if show_intermediate:
        cv2.namedWindow("灰度图", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("灰度图", width, height)
        cv2.imshow("灰度图", gray)
        cv2.waitKey(1)  # 刷新窗口
        while True:
            choice = input("输入 y 继续: ").strip().lower()
            if choice == 'y':
                break
            print("请输入 y 继续")
        cv2.destroyWindow("灰度图")  # 先销毁窗口
        cv2.waitKey(1)  # 清理事件队列
    
    # 边缘检测
    edges = cv2.Canny(gray, 50, 150)
    
    # 展示边缘检测结果
    if show_intermediate:
        cv2.namedWindow("边缘检测", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("边缘检测", width, height)
        cv2.imshow("边缘检测", edges)
        cv2.waitKey(1)  # 刷新窗口
        while True:
            choice = input("输入 y 继续: ").strip().lower()
            if choice == 'y':
                break
            print("请输入 y 继续")
        cv2.destroyWindow("边缘检测")  # 先销毁窗口
        cv2.waitKey(1)  # 清理事件队列
    
    # 轮廓检测
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 九宫格判断：接近正方形，能检测到多个规则轮廓
    if 0.9 < aspect_ratio < 1.1:
        # 检查是否有9个左右的网格区域
        grid_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if 500 < area < (width * height) / 5:
                grid_count += 1
        
        if grid_count >= 6:
            print("规则判断: 九宫格验证码")
            return "nine_grid"
    
    # 滑块判断：横向长图 + 存在半透明方形缺口（内部比外部明显更亮）
    aspect_ratio = width / height
    edge_density = cv2.countNonZero(edges) / (width * height)
    
    if aspect_ratio > 1.3 and 0.05 < edge_density < 0.35:
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        total_area = width * height
        vis_contours = image.copy() if show_intermediate else None
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect = w / h if h > 0 else 0
            
            # 1. 形状筛选：接近正方形，面积占全图 1%~25%，不在极边缘
            if not (0.6 < aspect < 1.4 and 
                    total_area * 0.01 < area < total_area * 0.25 and
                    y > height * 0.05 and y + h < height * 0.95 and
                    x > width * 0.05 and x + w < width * 0.95):
                continue
            
            # 2. 亮度筛选：缺口是半透明遮罩，内部比外部邻域明显更亮
            inner = gray[y:y+h, x:x+w]
            inner_mean = float(np.mean(inner))
            
            # 计算外部邻域平均亮度（挖去内部）
            pad = max(5, min(w, h) // 3)
            y1, y2 = max(0, y-pad), min(height, y+h+pad)
            x1, x2 = max(0, x-pad), min(width, x+w+pad)
            outer = gray[y1:y2, x1:x2].copy().astype(np.float32)
            oy1, oy2 = y - y1, y + h - y1
            ox1, ox2 = x - x1, x + w - x1
            outer[oy1:oy2, ox1:ox2] = np.nan
            outer_mean = float(np.nanmean(outer))
            
            brightness_diff = inner_mean - outer_mean
            
            # 真正的滑块缺口：内部比外部明显更亮（差值 > 8）
            if brightness_diff > 8:
                if show_intermediate:
                    cv2.rectangle(vis_contours, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(vis_contours, f"+{brightness_diff:.0f}", (x, y-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.namedWindow("滑块缺口检测", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("滑块缺口检测", width, height)
                    cv2.imshow("滑块缺口检测", vis_contours)
                    cv2.waitKey(1)
                    while True:
                        choice = input("输入 y 继续: ").strip().lower()
                        if choice == 'y':
                            break
                        print("请输入 y 继续")
                    cv2.destroyWindow("滑块缺口检测")
                    cv2.waitKey(1)
                
                print(f"规则判断: 滑块验证码 (缺口@({x},{y}), 亮度差={brightness_diff:.1f})")
                return "slider"
            elif show_intermediate:
                # 红色标注不符合亮度条件的候选框
                cv2.rectangle(vis_contours, (x, y), (x+w, y+h), (0, 0, 255), 1)
        
        if show_intermediate:
            cv2.namedWindow("滑块缺口检测", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("滑块缺口检测", width, height)
            cv2.imshow("滑块缺口检测", vis_contours)
            cv2.waitKey(1)
            while True:
                choice = input("输入 y 继续: ").strip().lower()
                if choice == 'y':
                    break
                print("请输入 y 继续")
            cv2.destroyWindow("滑块缺口检测")
            cv2.waitKey(1)
    
    # 算术/OCR判断：尝试用OCR检测
    try:
        # 使用 ddddocr 预检测
        from captcha_interfaces import recognize_ocr
        
        # 临时保存图片用于 OCR 识别
        temp_path = "temp_captcha_for_ocr.png"
        cv2.imwrite(temp_path, image)
        
        ocr_result = recognize_ocr(temp_path)
        text = ocr_result.get("text", "")
        
        # 删除临时文件
        import os
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if text:
            # 检查是否包含运算符
            operators = "+-×x÷/"
            has_operator = any(op in text for op in operators)
            has_digit = any(c.isdigit() for c in text)
            
            if has_operator and has_digit:
                print("规则判断: 算术验证码")
                return "math"
            else:
                print("规则判断: OCR文字验证码")
                return "ocr"
    except Exception as e:
        print(f"OCR预检测失败: {e}")
        pass
    
    # 默认返回OCR类型
    print("规则判断: OCR文字验证码（默认）")
    return "ocr"


if __name__ == "__main__":
    # 测试示例
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python opencv.py <图片路径> [--show]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    show_intermediate = "--show" in sys.argv
    
    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图片: {image_path}")
        sys.exit(1)
    
    # 分析类型
    captcha_type = analyze_captcha_type_by_rules(image, show_intermediate)
    print(f"\n最终识别类型: {captcha_type}")