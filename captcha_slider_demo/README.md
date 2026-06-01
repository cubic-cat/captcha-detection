# 滑块验证码缺口定位模块（YOLO 版）

## 1. 功能说明

本模块用于离线识别自建或授权测试环境下的滑块验证码缺口位置。

输入一张滑块验证码图片后，程序会使用 YOLO 检测模型定位缺口区域，并返回缺口中心点坐标、检测框和置信度。

---

## 2. 项目结构

```text
captcha_slider_demo/
│
├── demo_slider.py
├── slider_yolo.py
├── requirements.txt
├── README.md
│
├── models/
│   └── slider_detect/
│       └── weights/
│           └── best.pt
│
└── test_images/
    └── slider_001.jpg
```

---

## 3. 环境依赖

安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：

```text
ultralytics
opencv-python
numpy
```

---

## 4. 运行 demo

在项目根目录下运行：

```bash
python demo_slider.py
```

如果使用指定 Python 版本，也可以运行：

```bash
py -3.12 demo_slider.py
```

---

## 5. 输出示例

```python
{
    "type_id": 1,
    "type_name": "slider",
    "success": True,
    "answer": {
        "target_x": 202,
        "target_y": 76,
        "box": {
            "x1": 180,
            "y1": 54,
            "x2": 225,
            "y2": 99
        }
    },
    "confidence": 0.9687,
    "message": "gap detected"
}
```

其中：

- `target_x` 表示缺口中心点横坐标；
- `target_y` 表示缺口中心点纵坐标；
- `box` 表示 YOLO 检测到的缺口框；
- `confidence` 表示模型检测置信度；
- `success` 表示是否检测成功。

---

## 6. 核心接口

核心识别类为：

```python
SliderYoloRecognizer
```

调用方式如下：

```python
from slider_yolo import SliderYoloRecognizer


model_path = "models/slider_detect/weights/best.pt"
image_path = "test_images/slider_001.jpg"

recognizer = SliderYoloRecognizer(model_path)
result = recognizer.recognize(image_path)

print(result)
```

接口返回值为 `dict`，方便后续系统整合。

---

## 7. 模块流程

整体流程如下：

```text
输入滑块验证码图片
        ↓
YOLO 检测模型定位缺口
        ↓
提取置信度最高的检测框
        ↓
计算缺口中心点坐标
        ↓
返回检测结果
```

---

## 8. 当前版本说明

当前版本为流程验证版，使用自建合成数据训练 YOLO 检测模型，主要用于验证滑块缺口定位流程和系统接口。

本次训练配置如下：

```text
训练集数量：500 张
验证集数量：100 张
训练轮数：30 epochs
检测类别：gap
```

当前测试结果中，模型能够较准确地定位缺口区域，示例输出置信度约为 `0.9687`。

后续如果需要提升真实图片效果，可以替换为更真实的滑块数据重新训练模型，但接口格式可以保持不变。

---

## 9. 注意事项

本模块仅用于自建或授权测试环境下的离线图像识别实验，不用于真实网站验证码绕过、自动点击或规避安全验证机制。