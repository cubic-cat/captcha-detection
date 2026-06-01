# 九宫格验证码识别模块（YOLO 版）

## 1. 功能说明

本模块用于离线识别自建或授权测试环境下的九宫格图像验证码。

输入一张 3×3 九宫格图片后，程序会完成以下步骤：

1. 将整张图片平均切分为 9 个小格；
2. 使用 YOLO 分类模型识别每个小格的类别；
3. 找出出现次数不少于 3 次的类别；
4. 返回对应的格子编号。

格子编号规则如下：

```text
1 2 3
4 5 6
7 8 9
```

---

## 2. 项目结构

```text
captcha_yolo_demo/
│
├── demo_yolo.py
├── nine_grid_yolo.py
├── requirements.txt
├── README.md
│
├── models/
│   └── nine_grid_cls/
│       └── weights/
│           └── best.pt
│
├── test_images/
│   └── nine_grid_001.jpg
│
└── outputs_yolo/
    ├── cell_1.jpg
    ├── cell_2.jpg
    ├── cell_3.jpg
    ├── cell_4.jpg
    ├── cell_5.jpg
    ├── cell_6.jpg
    ├── cell_7.jpg
    ├── cell_8.jpg
    └── cell_9.jpg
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
python demo_yolo.py
```

如果使用指定 Python 版本，也可以运行：

```bash
py -3.12 demo_yolo.py
```

---

## 5. 输出示例

运行成功后，输出格式类似：

```python
{
    "type_id": 10,
    "type_name": "nine_grid",
    "success": True,
    "answer": [1, 4, 7],
    "confidence": 0.92,
    "cell_predictions": [
        {"cell_id": 1, "class": "cat", "confidence": 0.94},
        {"cell_id": 2, "class": "dog", "confidence": 0.91},
        {"cell_id": 3, "class": "car", "confidence": 0.90},
        {"cell_id": 4, "class": "cat", "confidence": 0.93},
        {"cell_id": 5, "class": "bus", "confidence": 0.89},
        {"cell_id": 6, "class": "dog", "confidence": 0.88},
        {"cell_id": 7, "class": "cat", "confidence": 0.92},
        {"cell_id": 8, "class": "car", "confidence": 0.87},
        {"cell_id": 9, "class": "bus", "confidence": 0.86}
    ],
    "message": "recognized class: cat"
}
```

其中：

- `answer` 表示需要选择的格子编号；
- `confidence` 表示最终选择类别的平均置信度；
- `cell_predictions` 表示 9 个小格各自的预测类别和置信度。

---

## 6. 核心接口

核心识别类为：

```python
NineGridYoloRecognizer
```

调用方式如下：

```python
from nine_grid_yolo import NineGridYoloRecognizer


model_path = "models/nine_grid_cls/weights/best.pt"
image_path = "test_images/nine_grid_001.jpg"

recognizer = NineGridYoloRecognizer(model_path)
result = recognizer.recognize(image_path)

print(result)
```

接口返回值为 `dict`，方便后续系统整合。

---

## 7. 模块流程

整体流程如下：

```text
输入九宫格图片
        ↓
切分为 9 个小格
        ↓
YOLO 分类模型识别每个小格
        ↓
统计各类别出现位置
        ↓
选择出现不少于 3 次的类别
        ↓
返回对应格子编号
```

---

## 8. 当前版本说明

当前版本为流程验证版，主要用于完成小组项目中的九宫格识别模块原型。

当前模型使用自建测试数据训练，主要用于验证：

- 九宫格切分流程；
- YOLO 分类模型调用流程；
- 统一接口输出格式；
- 后续系统整合方式。

如果后续需要提升真实图片识别效果，需要准备更真实的九宫格小图数据集，并重新训练 YOLO 分类模型。

---

## 9. 注意事项

本模块仅用于自建或授权测试环境下的离线图像识别实验，不用于真实网站验证码绕过、自动点击或规避安全验证机制。