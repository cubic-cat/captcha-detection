#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用 captcha 库生成验证码图片数据集
生成 1000 张用于 OCR 测试的验证码图片
"""

import os
import random
import string

try:
    from captcha.image import ImageCaptcha
except ImportError:
    print("Error: captcha 库未安装，请先安装: pip install captcha")
    exit(1)

def generate_captcha_images(output_dir='images', count=1000, length=4):
    """
    生成验证码图片
    
    Args:
        output_dir: 输出目录
        count: 生成图片数量
        length: 验证码字符长度
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 字符集：数字 + 大小写字母
    charset = string.digits + string.ascii_uppercase + string.ascii_lowercase
    
    # 创建验证码生成器
    image = ImageCaptcha(width=160, height=60)
    
    print(f"开始生成 {count} 张验证码图片...")
    
    for i in range(count):
        # 随机生成验证码文本
        captcha_text = ''.join(random.choices(charset, k=length))
        
        # 生成图片
        data = image.generate(captcha_text)
        
        # 保存图片（文件名包含验证码内容）
        filename = f"{i:04d}_{captcha_text}.png"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'wb') as f:
            f.write(data.read())
        
        # 进度显示
        if (i + 1) % 100 == 0:
            print(f"已生成 {i + 1}/{count} 张图片")
    
    print(f"完成！所有图片已保存到 {output_dir} 目录")

if __name__ == "__main__":
    generate_captcha_images(output_dir='images', count=1000, length=4)
