# 九宫格验证码识别模块（真实图片 YOLO 版）

## 1. 项目简介

本模块用于离线识别自建或授权测试环境下的九宫格图像验证码。

输入一张 3×3 九宫格图片后，系统会：

1. 将图片切分为 9 个小格；
2. 使用 YOLO 分类模型识别每个小格中的真实图片类别；
3. 根据目标类别和决策策略，输出需要选择的格子编号；
4. 返回识别结果、置信度和每个小格的预测信息。

格子编号规则如下：

```text
1 2 3
4 5 6
7 8 9
```

---

## 2. 当前效果

当前版本使用 CIFAR-10 中的真实图片类别构建训练数据和九宫格测试图。

当前支持类别：

```text
cat
dog
automobile
truck
bird
horse
```

批量评估结果：

```text
测试总数：100
正确数量：96
错误数量：4
准确率：96.00%
平均置信度：0.9185
```

错误样本主要集中在 cat、dog 等外观相近类别，说明模型在低分辨率相似动物图像上仍存在少量混淆。

---

## 3. 项目结构

```text
captcha_nine_grid_real_demo/
│
├── demo_yolo_real.py                  # 单张九宫格识别 demo
├── evaluate_nine_grid.py              # 批量评估脚本
├── nine_grid_yolo.py                  # 核心识别模块
├── prepare_real_nine_grid_dataset.py  # 生成真实图片分类数据集和九宫格测试图
├── train_nine_grid_real.py            # 训练 YOLO 分类模型
├── nine_grid_eval_result.json         # 当前批量评估结果
├── requirements.txt                   # 依赖文件
├── README.md                          # 项目说明
├── .gitignore                         # Git 忽略文件
│
├── models/
│   └── nine_grid_real_cls/
│       └── weights/
│           └── best.pt                # 已训练好的模型权重
│
└── test_images_real/
    ├── nine_grid_real_001.jpg
    ├── ...
    └── labels.json                    # 测试图片标准答案
```

说明：

```text
datasets/ 和 raw_datasets/ 未上传到 GitHub。
如需重新训练，可运行 prepare_real_nine_grid_dataset.py 自动生成。
```

---

## 4. 环境依赖

安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：

```text
ultralytics
opencv-python
numpy
torchvision
pillow
```

---

## 5. 单张图片 demo

运行：

```bash
python demo_yolo_real.py
```

运行后会输出单张九宫格图片的识别结果，并与 `labels.json` 中的标准答案进行对比。

输出示例：

```python
{
    "type_id": 10,
    "type_name": "nine_grid",
    "success": True,
    "answer": [1, 2, 6],
    "confidence": 0.9836,
    "target_class": "horse",
    "expected_count": 3,
    "decision_mode": "target_class",
    "grid_bbox": None,
    "cell_predictions": [
        {
            "cell_id": 1,
            "class": "horse",
            "confidence": 0.99,
            "probs": {
                "cat": 0.0012,
                "dog": 0.0034,
                "automobile": 0.0001,
                "truck": 0.0001,
                "bird": 0.0020,
                "horse": 0.9932
            }
        }
    ],
    "message": "recognized target class by top-3: horse"
}
```

---

## 6. 批量评估

运行：

```bash
python evaluate_nine_grid.py
```

该脚本会读取：

```text
test_images_real/labels.json
```

然后对所有测试图片进行识别，并统计：

```text
测试总数
正确数量
错误数量
准确率
平均置信度
错误样本列表
```

评估结果会保存为：

```text
nine_grid_eval_result.json
```

---

## 7. 核心接口

核心识别类为：

```python
NineGridYoloRecognizer
```

基本调用方式：

```python
from nine_grid_yolo import NineGridYoloRecognizer


model_path = "models/nine_grid_real_cls/weights/best.pt"
image_path = "test_images_real/nine_grid_real_001.jpg"

recognizer = NineGridYoloRecognizer(model_path)

result = recognizer.recognize(
    image_path,
    target_class="horse",
    expected_count=3
)

print(result)
```

返回值为 `dict`，方便后续系统整合。

---

## 8. 决策策略

本模块支持两种决策方式。

### 8.1 已知目标数量：Top-K 策略

当前测试集中，目标类别固定出现 3 次，因此评估时使用：

```python
result = recognizer.recognize(
    image_path,
    target_class="dog",
    expected_count=3
)
```

系统会选择 9 个小格中属于 `dog` 概率最高的 3 个格子。

---

### 8.2 未知目标数量：阈值筛选策略

真实场景中，目标数量不一定固定。  
例如“请选择所有包含汽车的图片”，可能有 1 个、2 个、3 个或更多目标。

此时可以不传 `expected_count`，改用阈值筛选：

```python
result = recognizer.recognize(
    image_path,
    target_class="dog",
    expected_count=None,
    min_conf=0.5
)
```

系统会选择所有 `dog` 概率大于 `min_conf` 的格子。

---

## 9. 九宫格区域裁剪

默认情况下，系统认为整张输入图片就是九宫格。

如果输入是完整截图，九宫格只位于其中一部分，可以传入 `grid_bbox`：

```python
result = recognizer.recognize(
    image_path,
    target_class="cat",
    expected_count=3,
    grid_bbox=[x1, y1, x2, y2]
)
```

其中：

```text
grid_bbox = [九宫格左上角 x, 九宫格左上角 y, 九宫格右下角 x, 九宫格右下角 y]
```

---

## 10. 重新生成数据集

如果需要重新生成真实图片分类数据集和九宫格测试图，可以运行：

```bash
python prepare_real_nine_grid_dataset.py
```

该脚本会自动完成：

1. 下载或读取 CIFAR-10 数据集；
2. 生成 YOLO 分类任务所需的数据集；
3. 生成真实图片九宫格测试图；
4. 生成对应的标准答案 `labels.json`。

生成后的主要目录包括：

```text
datasets/nine_grid_real_cls/
raw_datasets/
test_images_real/
```

其中 `datasets/` 和 `raw_datasets/` 体积较大，默认不上传到 GitHub。

---

## 11. 重新训练模型

如果需要重新训练 YOLO 分类模型，可以先运行：

```bash
python prepare_real_nine_grid_dataset.py
```

然后运行：

```bash
python train_nine_grid_real.py
```

训练完成后，模型会保存到：

```text
models/nine_grid_real_cls/weights/best.pt
```

---

## 12. 当前版本与真实场景的差别

当前版本是流程验证版，与真实验证码场景仍有一定差别：

```text
当前测试图为自建生成的标准 3×3 九宫格
真实验证码可能包含提示文字、边框间距、复杂背景或非标准裁剪区域
当前类别来自 CIFAR-10，类别数量和真实验证码类别仍有差距
真实场景中目标数量不一定固定，因此模块同时支持阈值筛选模式
```

后续可改进方向：

```text
加入结果可视化
使用更真实的验证码图片数据重新训练模型
加入九宫格区域自动检测
加入更多类别
进行阈值调参实验
```

---

## 13. 注意事项

本模块仅用于自建或授权测试环境下的离线图像识别实验，不用于真实网站验证码绕过、自动点击或规避安全验证机制。