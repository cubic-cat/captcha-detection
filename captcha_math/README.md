# 计算题验证码识别模块（YOLO 版）

## 1. 项目简介

本模块用于离线识别自建或授权测试环境下的计算题验证码。

输入一张计算题验证码图片后，系统会：

1. 使用 YOLO 检测模型识别图片中的数字和运算符；
2. 按检测框的横坐标从左到右排序；
3. 将检测结果转换为数学表达式；
4. 自动计算表达式结果；
5. 返回表达式、答案、置信度和检测详情。

当前版本支持：

```text
一位数计算：4+8、7-2、3x5
两位数计算：12+3、8x15、23-9
中文单数字计算：三+五、七x二、九-四
```

当前支持的运算符包括：

```text
+
-
x
```

---

## 2. 当前效果

当前版本在自建测试集上进行批量评估，结果如下：

```text
测试总数：300
表达式识别正确数：299
答案计算正确数：299
错误数量：1
表达式准确率：99.67%
答案准确率：99.67%
平均置信度：0.9697
```

错误样本示例：

```text
math_048.jpg | true expr: 6x14 | pred expr: 16x14
```

该错误主要是因为数字 `1` 较细，容易与干扰线或字符边缘混淆。整体来看，当前模型在增强干扰后的测试集上仍保持了较高准确率。

---

## 3. 数据集来源说明

本项目使用的数据集为**自建合成数据集**，不是从真实网站验证码中采集。

数据集由 `generate_math_dataset.py` 自动生成，生成方式如下：

1. 随机生成计算表达式；
2. 使用 OpenCV 绘制阿拉伯数字和运算符；
3. 使用 PIL 绘制中文数字；
4. 随机加入彩色背景、彩色噪声点、干扰线、字符颜色变化和轻微模糊；
5. 自动记录每个数字和运算符的位置；
6. 自动生成 YOLO 检测任务所需的标签文件。

因此，本模块不需要人工标注数据。

当前生成的数据规模：

```text
训练集：6000 张
验证集：1200 张
测试集：300 张
```

---

## 4. 检测类别

当前 YOLO 检测类别包括：

```text
num0
num1
num2
num3
num4
num5
num6
num7
num8
num9

cn0
cn1
cn2
cn3
cn4
cn5
cn6
cn7
cn8
cn9

plus
minus
times
```

其中：

```text
num0 ~ num9  表示阿拉伯数字 0~9
cn0 ~ cn9    表示中文数字 零~九
plus         表示加号 +
minus        表示减号 -
times        表示乘号 x
```

模型检测到中文数字后，会将其统一转换为阿拉伯数字参与计算。例如：

```text
三+五 → 3+5 → 8
七x二 → 7x2 → 14
```

---

## 5. 项目结构

```text
captcha_math_demo/
│
├── demo_math.py                # 单张计算题验证码识别 demo
├── evaluate_math.py            # 批量评估脚本
├── math_yolo.py                # 核心识别模块
├── generate_math_dataset.py    # 数据集生成脚本
├── train_math_yolo.py          # YOLO 检测模型训练脚本
├── math_eval_result.json       # 当前批量评估结果
├── requirements.txt            # 依赖文件
├── README.md                   # 项目说明文档
│
├── models/
│   └── math_detect/
│       └── weights/
│           └── best.pt         # 已训练好的 YOLO 检测模型
│
└── test_images/
    ├── math_001.jpg
    ├── ...
    └── labels.json             # 测试图片标准答案
```

说明：

```text
datasets/ 和 runs/ 一般不上传或不交付。
datasets/ 可通过 generate_math_dataset.py 重新生成。
runs/ 是 YOLO 训练或预测过程中的临时输出。
```

---

## 6. 环境依赖

安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：

```text
ultralytics
opencv-python
numpy
pillow
```

如果需要使用 GPU 训练，需要安装 CUDA 版本的 PyTorch。当前测试环境使用的是：

```text
torch 2.12.0+cu126
NVIDIA GeForce RTX 4060 Laptop GPU
```

---

## 7. 单张图片 demo

运行：

```bash
python demo_math.py
```

运行后，程序会读取：

```text
test_images/math_001.jpg
```

并输出识别结果，同时与 `labels.json` 中的标准答案进行对比。

输出示例：

```python
{
    "type_id": 19,
    "type_name": "math_captcha",
    "success": True,
    "expression": "4x8",
    "answer": 32,
    "confidence": 0.9787,
    "detections": [
        {
            "class": "num4",
            "token": "4",
            "confidence": 0.9877,
            "box": {
                "x1": 38,
                "y1": 19,
                "x2": 75,
                "y2": 68
            },
            "center_x": 57.05
        },
        {
            "class": "times",
            "token": "x",
            "confidence": 0.9721,
            "box": {
                "x1": 80,
                "y1": 19,
                "x2": 112,
                "y2": 69
            },
            "center_x": 96.34
        },
        {
            "class": "num8",
            "token": "8",
            "confidence": 0.9763,
            "box": {
                "x1": 125,
                "y1": 18,
                "x2": 161,
                "y2": 68
            },
            "center_x": 143.59
        }
    ],
    "message": "calculated"
}
```

字段说明：

```text
expression   # 识别出的数学表达式
answer       # 表达式计算结果
confidence   # 本次使用的检测框平均置信度
detections   # YOLO 检测出的数字和运算符信息
message      # 识别状态说明
```

---

## 8. 批量评估

运行：

```bash
python evaluate_math.py
```

该脚本会读取：

```text
test_images/labels.json
```

然后对所有测试图片进行识别，并统计：

```text
测试总数
表达式识别正确数
答案计算正确数
表达式准确率
答案准确率
平均置信度
错误样本列表
```

评估结果会保存为：

```text
math_eval_result.json
```

---

## 9. 核心接口

核心识别类为：

```python
MathYoloRecognizer
```

调用方式如下：

```python
from math_yolo import MathYoloRecognizer


model_path = "models/math_detect/weights/best.pt"
image_path = "test_images/math_001.jpg"

recognizer = MathYoloRecognizer(model_path)
result = recognizer.recognize(image_path)

print(result)
```

接口返回值为 `dict`，方便后续系统整合。

---

## 10. 模块流程

整体流程如下：

```text
输入计算题验证码图片
        ↓
YOLO 检测数字和运算符
        ↓
按照检测框 x 坐标从左到右排序
        ↓
中文数字统一转换为阿拉伯数字
        ↓
转换为表达式
        ↓
计算表达式结果
        ↓
返回识别结果
```

示例：

```text
输入图片内容：七 x 二
YOLO 检测结果：cn7、times、cn2
转换表达式：7x2
最终答案：14
```

---

## 11. 重新生成数据集

如果需要重新生成训练集、验证集和测试集，可以运行：

```bash
python generate_math_dataset.py
```

该脚本会自动生成：

```text
datasets/math_detect/images/train/
datasets/math_detect/images/val/
datasets/math_detect/labels/train/
datasets/math_detect/labels/val/
test_images/
test_images/labels.json
```

其中：

```text
datasets/math_detect/   # YOLO 检测训练数据
test_images/            # 测试图片和标准答案
```

---

## 12. 重新训练模型

如果需要重新训练 YOLO 检测模型，可以先运行：

```bash
python generate_math_dataset.py
```

然后运行：

```bash
python train_math_yolo.py
```

训练完成后，模型会保存到：

```text
models/math_detect/weights/best.pt
```

之后再次运行：

```bash
python demo_math.py
```

即可使用重新训练后的模型进行识别。

---

## 13. 当前版本说明

当前版本为计算题验证码流程验证版，主要用于验证：

```text
YOLO 检测数字和运算符
中文数字识别与转换
检测结果排序
表达式构建
表达式计算
批量评估
系统整合接口
```

当前版本与真实计算题验证码仍有一定差别：

```text
当前数据集为程序合成数据，虽然加入了彩色干扰和噪声，但复杂度仍低于真实验证码
当前中文数字只支持 零~九，不支持 十、百 等中文多位数表达
当前表达式结构为 number operator number
暂不支持多步运算、括号、除法或等号
真实验证码可能存在更复杂的扭曲、粘连、遮挡和背景纹理
```

后续可改进方向：

```text
支持中文多位数，例如 十二+三、二十-七
加入除法、括号和多步运算
加入字符旋转、透视扭曲、粘连和遮挡
加入结果可视化
使用更真实的验证码样本重新训练模型
```

---

## 14. 注意事项

本模块仅用于自建或授权测试环境下的离线图像识别实验，不用于真实网站验证码绕过、自动提交或规避安全验证机制。