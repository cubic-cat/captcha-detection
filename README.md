# 智能验证码识别系统

本项目实现了一套多类型验证码识别系统，支持 **OCR 字符验证码、算术计算验证码、九宫格点选验证码、滑块拼图验证码** 四类识别任务。系统采用 **多模态前置分类 + 专项 YOLO 子模型识别** 的分层架构，实现验证码类型判断、区域框选、专项识别和前端可视化展示。

## 基础数字图像处理模块

`MyUi.py` 实现了一个基于 **PyQt5 + OpenCV** 的基础数字图像处理模块，提供图像导入、图像预处理、滤波增强、边缘检测、形态学处理和结果保存等功能。该模块可用于对验证码图像进行基础观察和预处理，为后续验证码识别任务提供图像处理基础。

### 主要功能

- 图像导入、保存与处理前后对比显示
- 灰度化、二值化等基础处理
- 灰度直方图、直方图均衡化
- 均值滤波、中值滤波、低通滤波、高通滤波
- Roberts、Prewitt、Sobel、LoG、Laplacian、Canny 边缘检测
- 腐蚀、膨胀、开运算、闭运算等形态学操作

### 运行环境

- Python
- PyQt5
- OpenCV
- NumPy
- Pillow
- Matplotlib

### 运行方式

```bash
python MyUi.py
```

## 成员分工

| 成员姓名 | 学号 | 分工 |
|---|---|---|
| 易方馨 | 10235101461 | OCR 模块实现、多模态模型层实现、前端实现、报告书写 |
| 王琦琦 | 10245101548 | 九宫格、计算、滑块模块实现、PPT 制作、汇报 |

## 一、项目介绍

互联网服务全面普及后，验证码作为核心人机核验手段，广泛应用于账号注册、登录、支付、身份核验等业务场景，用于抵御爬虫注册、账号暴力破解、恶意接口调用等网络违规行为。当前主流验证码分为字符 OCR、算术计算、九宫格点选、滑块拼图四大类型，且大多添加干扰线、噪点、复杂背景、字符形变、元素遮挡等防护设计，识别难度大幅提升。

现有识别方案存在明显缺陷：传统模板匹配、规则图像处理方法抗干扰能力弱，仅适配简易无干扰验证码；未经专项微调的多模态大模型针对复杂场景识别准确率低，推理速度慢，鲁棒性不足，无法适配多类型验证码批量识别需求。

针对以上问题，本项目采用“先识别类型，后调用专门微调后的 YOLO 模型进行识别”的方案，搭建了一套完整的验证码识别系统。该系统避免多类别识别特征互相干扰，提升复杂干扰场景识别精度，兼顾推理速度与泛化能力，后续可通过 MCP 服务，为当前广泛应用的 GUI Agent 提供人机验证能力。

## 二、项目实现

### 2.1 整体架构

该系统分为前端展示、多模态模型层以及专项验证码识别层，共 3 重结构：

- **前端可视化界面**：基于 Flask 搭建 Web 服务，提供图片批量上传、识别结果可视化、参数选择等交互能力。
- **多模态模型层**：调用本地 Ollama 部署的 Qwen3.5-2b 多模态模型自动区分验证码类型并标出基于 canvas 的验证码区域坐标。
- **专项识别层**：包含 OCR、计算题、九宫格、滑块识别 4 个子模块，每个子模块由独立 YOLO 模型组成，对外均封装为标准统一接口，方便调用。

![系统整体架构](assets/architecture.jpeg)

### 2.2 多模态模型层：类别判断与坐标框选

该模块是全系统的调度中枢，实现验证码分类与坐标框选，具体实现逻辑如下。

#### 1. 提示词设置

通过提示词约束模型输出可解析的坐标、类别。当验证码类型为九宫格时，会额外提取需要选取的目标，如猫、狗等。

```text
你需要完成三项任务：
1. 判断验证码类别；
2. 输出验证码在图片中的边界框坐标；
3. 如果是九宫格验证码，识别需要点击的目标类型。

仅返回标准 JSON，禁止输出任何额外解释、文字说明。

## 验证码识别
验证码类型仅支持以下四类：
- math：算术验证码，包含数字与运算符号，其中数字有阿拉伯数字（如 1）与中文数字（如“一”）2 类，所以若图片中有计算符号，则可认为是 math
- nine_grid：3×3 九宫格点选验证码，包含 9 个格子，每个格子中有不同的图案
- slider：滑动拼图验证码，存在缺口与滑块
- ocr：常规字母 / 数字文字验证码

## 九宫格目标识别
如果验证码类型是 nine_grid（九宫格），请识别需要点击的目标图案类型（如 cat, dog, bird 等，使用常见英文单词）。
如果不是 nine_grid 类型，nine_grid_target 字段设为 null。

## 坐标输出
请使用如下标准坐标：以图片左上角为原点，x 轴向右，y 轴向下；用像素的绝对坐标表示；满足约束：0 ≤ x1 < x2 ≤ {img_width}，0 ≤ y1 < y2 ≤ {img_height}。
坐标选定只需框出验证码区域，无需包含其他元素（如文字、图标等）。

## JSON 输出规范
{"bbox": [x1, y1, x2, y2], "captcha_type": "对应类型标识", "nine_grid_target": "目标类型或 null"}
```

#### 2. 模型调用

使用上述提示词，调用本地化部署的多模态模型 **Qwen3.5-2b**，并输入需要识别的图片。

#### 3. 结果提取与图片剪裁

模型结果输出后，系统会提取模型有效输出，并根据 `captcha_type` 选择后续验证码处理模块进行下一步处理。同时会将图片按照 `bbox` 定位并裁剪，作为验证码识别的新输入图片。

![九宫格输入示例](assets/nine_grid_input.png)

输出示例：

```json
{
  "bbox": [67, 522, 1657, 2124],
  "captcha_type": "nine_grid",
  "nine_grid_target": "cat"
}
```

#### 4. 重试机制

该模块具备模型重试机制。当结果无法正确提取时，会触发重试，重新调用模型，直至输出可以正确提取或达到最大上限（3 次）。

采用多模态模型而非 YOLO 模型作为分类模型的原因是：多模态模型具备更强的泛化能力，能够识别版式变形、新增干扰样式的非常规验证码，解决传统单一分类模型对小众变体验证码识别失效的问题；同时多模态模型更具备拓展性，当新增验证码类别时，YOLO 模型需要重新训练，而多模态模型只需调整 Prompt 即可。

### 2.3 专项识别层

该层包含 OCR、计算题、九宫格、滑块识别 4 个子模块，每个子模块均通过 **数据集准备 → 模型训练 → 函数封装** 3 个步骤实现。

#### 2.3.1 九宫格识别模块

**数据集准备**：依托 CIFAR-10 公开图像构建数据集，脚本 `prepare_real_nine_grid_dataset.py` 筛选 6 类目标图像，统一缩放为 100×100 单元格，生成 YOLO 分类数据集；训练集每类 2000 张、验证集每类 500 张，自动合成 3×3 九宫格测试图并标注目标标签。

**模型训练**：选用轻量化 YOLOv8n-cls 分类模型，输入尺寸 160×160，迭代 30 轮，批次大小 16，最优权重持久化保存。

**函数封装**：`NineGridYoloRecognizer` 实现完整推理逻辑：将原图切分为 9 个单元格逐格分类；支持三种识别策略，可根据已知目标数量、置信度阈值、重复出现频次筛选目标格子，最终输出点击坐标、类别与置信度。

#### 2.3.2 OCR 识别模块

**数据集准备**：`generate_captcha.py` 自动生成 4 位大小写字母 + 数字验证码图片，分辨率 160×60，文件名绑定真实文本用于效果评估，总量 1000 张。

**模型训练**：选用轻量化 YOLOv8n 分类模型，输入尺寸 320×320，迭代 50 轮，批次大小 32，最优权重持久化保存。

**函数封装**：`recognize_ocr` 统一处理图像输入，调用 YOLOv8n 模型完成文字提取，增加异常捕获逻辑，保证输出格式标准化。

#### 2.3.3 滑块验证码识别模块

**数据集准备**：滑块模块的数据集来自开源网站，位于 `captcha_slider/dataset/` 目录下，包含 1000 张 320×160 的滑块验证码背景图，以及 `info/` 目录下对应的 LabelMe 格式标注文件。每张图通过矩形框标出缺口区域（类别为 `gap`），标注信息随后转换为 YOLO 目标检测格式，并生成 `data.yaml` 数据集配置文件，按 8:2 划分为训练集与验证集，用于训练缺口定位模型。

**模型训练**：选用轻量化 YOLOv8n 检测模型，输入尺寸 640×640，迭代 50 轮，批次大小 32，启用早停（patience=10）与训练曲线绘制。训练完成后，最优权重持久化保存。

**函数封装**：`detect_slider_gap` 统一处理图像输入，调用 YOLOv8n 检测模型预测缺口边界框，增加异常捕获逻辑。默认取置信度最高的边界框作为缺口位置，并计算其中心坐标与边界框信息返回，保证输出格式标准化。

#### 2.3.4 计算题验证码识别模块

**数据集准备**：`generate_math_dataset.py` 合成混合数字数据集，同时支持阿拉伯、中文数字表达式，添加噪点、干扰线、模糊等干扰；自动生成 YOLO 检测标签，划分训练集 6000 张、验证集 1200 张、测试集 300 张。

**模型训练**：采用 YOLOv8n 目标检测模型，输入尺寸 320×320，训练 40 轮、批次 32，共识别 23 类目标（0-9 阿拉伯数字、0-9 中文数字、加减乘运算符）。

**推理封装**：`MathYoloRecognizer` 先检测图内所有数字与符号，按横坐标从左至右排序拼接表达式，统一将中文数字转换为阿拉伯数字，解析计算后输出最终结果。

### 2.4 前端可视化界面

为了提升系统的交互体验，项目开发了基于 Flask 的 Web 可视化界面。后端 `webapp/app.py` 提供图片上传、九宫格类别列表获取、自动识别等接口。前端页面包含原始图片展示、识别结果叠加图、图片翻页控件以及九宫格目标类别选择下拉框。系统在识别前会先调用多模态模型自动判断验证码类型，再根据类型调用对应的识别接口，最终将结果以 JSON 形式返回并渲染到页面上。

## 三、效果展示

### 九宫格识别效果

![九宫格识别效果](assets/effect_nine_grid.png)

### OCR 识别效果

![OCR 识别效果](assets/effect_ocr.png)

### 滑块识别效果

![滑块识别效果](assets/effect_slider.png)

### 计算题识别效果

![计算题识别效果](assets/effect_math.png)

## 四、项目总结

### 4.1 优点

1. **架构设计合理，解耦度高**：项目采用“多模态前置分类 + 专项 YOLO 子模型识别”的分层架构，实现先判定验证码类型、框选验证码区域、再路由对应专属模型识别的流程。该结构能够规避多类型验证码混训带来的特征干扰问题，整体架构解耦度高，模块独立可复用。
2. **容错机制完善，系统运行稳定性高**：系统内置多种兜底机制，多模态调用环节设置 3 次调用重试机制，规避网络、模型解析异常导致流程中断；同时各识别接口均添加异常捕获代码，统一返回标准化格式，避免单张图片识别失败导致整套程序崩溃。
3. **落地 YOLO 模型训练，项目工程量大**：项目完整落地四大验证码专项识别模块，完成九宫格、OCR、滑块、算术计算题四类 YOLOv8n 模型全流程训练工作，包含数据集准备、超参数调试、模型训练、代码封装。
4. **可应用到 GUI Agent 场景**：项目封装的验证码识别接口，可打包为 MCP 服务，赋能 GUI Agent 完成自动化人机核验，贴合智能自动化办公、智能运维等应用需求，具备实际工程落地价值。

### 4.2 不足

1. **数据集来源单一，真实场景泛化能力受限**：项目数据集大多为脚本合成数据集、开源公开数据集，计算题、字符 OCR 验证码均为代码自主生成，九宫格依托 CIFAR-10 静态图像合成，仅滑块使用少量开源标注实景图片，未采集各大互联网平台原生商用验证码。
2. **多模态模型存在性能短板，识别耗时偏高**：项目依托 Qwen3.5-2b 完成分类框选，相比轻量化 YOLO 分类模型推理耗时更长，增加整体识别链路时延。
3. **验证码品类与场景覆盖存在局限性**：系统仅包含 `math`、`nine_grid`、`slider`、`ocr` 四类基础验证码，未适配旋转点选、图文语义验证、动态 GIF 动图验证码等市面新型核验类型。

### 4.3 未来展望

1. **扩充数据集规模与品类，提升模型泛化能力**：后续将采集各大平台原生商用验证码，补充异形干扰、光影渐变、水印叠加的实景样本，优化合成数据集画风；扩充九宫格识别物体类别、拓展计算题运算规则，提升四类专项 YOLO 模型在真实业务场景的识别准确率。
2. **拓展验证码识别品类，完善系统功能**：新增旋转验证、动态 GIF 验证码识别模块，扩充系统适配类型；优化各 YOLO 模型超参数，引入图像预处理降噪算法，提升极端画质验证码识别稳定性。
3. **深化业务接口适配，赋能 GUI Agent 应用**：完成项目 MCP 服务的封装，支持对接 GUI Agent，打通人机核验全链路，实现验证码全自动识别交互，进一步丰富 GUI Agent 的使用场景。

## 五、附录

- 项目仓库：https://github.com/cubic-cat/captcha-detection
- 滑块数据集：https://universe.roboflow.com/15961850558-163-com/slider-vytcr-bacvj

## 附录：`MyUi.py` 完整代码

<details>
<summary>点击展开 MyUi.py</summary>

```python
# -*- coding: utf-8 -*-
import os
import sys
import traceback
# 图像处理模块
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
# PyQt5
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QMainWindow, QApplication, QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage, qRed, qGreen, qBlue
from PyQt5.QtCore import Qt


# ===================== UI界面类（你提供的完整UI） =====================
class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1265, 873)
        MainWindow.setMaximumSize(QtCore.QSize(10000, 10000))
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.horizontalLayout_15 = QtWidgets.QHBoxLayout(self.centralwidget)
        self.horizontalLayout_15.setObjectName("horizontalLayout_15")
        self.horizontalLayout_14 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_14.setObjectName("horizontalLayout_14")
        self.verticalLayout_14 = QtWidgets.QVBoxLayout()
        self.verticalLayout_14.setObjectName("verticalLayout_14")
        spacerItem = QtWidgets.QSpacerItem(20, 58, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem)
        self.line_14 = QtWidgets.QFrame(self.centralwidget)
        self.line_14.setFrameShape(QtWidgets.QFrame.VLine)
        self.line_14.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_14.setObjectName("line_14")
        self.verticalLayout_14.addWidget(self.line_14)
        self.verticalLayout_6 = QtWidgets.QVBoxLayout()
        self.verticalLayout_6.setObjectName("verticalLayout_6")
        self.horizontalLayout_5 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_5.setObjectName("horizontalLayout_5")
        self.line_7 = QtWidgets.QFrame(self.centralwidget)
        self.line_7.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_7.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_7.setObjectName("line_7")
        self.horizontalLayout_5.addWidget(self.line_7)
        self.text_6 = QtWidgets.QLabel(self.centralwidget)
        self.text_6.setObjectName("text_6")
        self.horizontalLayout_5.addWidget(self.text_6)
        self.line_8 = QtWidgets.QFrame(self.centralwidget)
        self.line_8.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_8.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_8.setObjectName("line_8")
        self.horizontalLayout_5.addWidget(self.line_8)
        self.verticalLayout_6.addLayout(self.horizontalLayout_5)
        self.verticalLayout_5 = QtWidgets.QVBoxLayout()
        self.verticalLayout_5.setObjectName("verticalLayout_5")
        self.horizontalLayout_6 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_6.setObjectName("horizontalLayout_6")
        self.Corrosion = QtWidgets.QPushButton(self.centralwidget)
        self.Corrosion.setObjectName("Corrosion")
        self.horizontalLayout_6.addWidget(self.Corrosion)
        self.Expansion = QtWidgets.QPushButton(self.centralwidget)
        self.Expansion.setObjectName("Expansion")
        self.horizontalLayout_6.addWidget(self.Expansion)
        self.verticalLayout_5.addLayout(self.horizontalLayout_6)
        self.horizontalLayout_7 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_7.setObjectName("horizontalLayout_7")
        self.Open = QtWidgets.QPushButton(self.centralwidget)
        self.Open.setObjectName("Open")
        self.horizontalLayout_7.addWidget(self.Open)
        self.Close = QtWidgets.QPushButton(self.centralwidget)
        self.Close.setObjectName("Close")
        self.horizontalLayout_7.addWidget(self.Close)
        self.verticalLayout_5.addLayout(self.horizontalLayout_7)
        self.verticalLayout_6.addLayout(self.verticalLayout_5)
        self.verticalLayout_14.addLayout(self.verticalLayout_6)
        spacerItem1 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem1)
        self.verticalLayout_9 = QtWidgets.QVBoxLayout()
        self.verticalLayout_9.setObjectName("verticalLayout_9")
        self.horizontalLayout_8 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_8.setObjectName("horizontalLayout_8")
        self.line_5 = QtWidgets.QFrame(self.centralwidget)
        self.line_5.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_5.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_5.setObjectName("line_5")
        self.horizontalLayout_8.addWidget(self.line_5)
        self.text_7 = QtWidgets.QLabel(self.centralwidget)
        self.text_7.setObjectName("text_7")
        self.horizontalLayout_8.addWidget(self.text_7)
        self.line_6 = QtWidgets.QFrame(self.centralwidget)
        self.line_6.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_6.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_6.setObjectName("line_6")
        self.horizontalLayout_8.addWidget(self.line_6)
        self.verticalLayout_9.addLayout(self.horizontalLayout_8)
        self.horizontalLayout_9 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_9.setObjectName("horizontalLayout_9")
        self.verticalLayout_7 = QtWidgets.QVBoxLayout()
        self.verticalLayout_7.setObjectName("verticalLayout_7")
        self.Roberts = QtWidgets.QPushButton(self.centralwidget)
        self.Roberts.setObjectName("Roberts")
        self.verticalLayout_7.addWidget(self.Roberts)
        self.Sobel = QtWidgets.QPushButton(self.centralwidget)
        self.Sobel.setObjectName("Sobel")
        self.verticalLayout_7.addWidget(self.Sobel)
        self.LoG = QtWidgets.QPushButton(self.centralwidget)
        self.LoG.setObjectName("LoG")
        self.verticalLayout_7.addWidget(self.LoG)
        self.horizontalLayout_9.addLayout(self.verticalLayout_7)
        self.verticalLayout_8 = QtWidgets.QVBoxLayout()
        self.verticalLayout_8.setObjectName("verticalLayout_8")
        self.Prewitt = QtWidgets.QPushButton(self.centralwidget)
        self.Prewitt.setObjectName("Prewitt")
        self.verticalLayout_8.addWidget(self.Prewitt)
        self.Laplacian = QtWidgets.QPushButton(self.centralwidget)
        self.Laplacian.setObjectName("Laplacian")
        self.verticalLayout_8.addWidget(self.Laplacian)
        self.Canny = QtWidgets.QPushButton(self.centralwidget)
        self.Canny.setObjectName("Canny")
        self.verticalLayout_8.addWidget(self.Canny)
        self.horizontalLayout_9.addLayout(self.verticalLayout_8)
        self.verticalLayout_9.addLayout(self.horizontalLayout_9)
        self.verticalLayout_14.addLayout(self.verticalLayout_9)
        spacerItem2 = QtWidgets.QSpacerItem(20, 78, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem2)
        self.verticalLayout_12 = QtWidgets.QVBoxLayout()
        self.verticalLayout_12.setObjectName("verticalLayout_12")
        self.horizontalLayout_10 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_10.setObjectName("horizontalLayout_10")
        self.line_9 = QtWidgets.QFrame(self.centralwidget)
        self.line_9.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_9.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_9.setObjectName("line_9")
        self.horizontalLayout_10.addWidget(self.line_9)
        self.text_5 = QtWidgets.QLabel(self.centralwidget)
        self.text_5.setObjectName("text_5")
        self.horizontalLayout_10.addWidget(self.text_5)
        self.line_10 = QtWidgets.QFrame(self.centralwidget)
        self.line_10.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_10.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_10.setObjectName("line_10")
        self.horizontalLayout_10.addWidget(self.line_10)
        self.verticalLayout_12.addLayout(self.horizontalLayout_10)
        self.horizontalLayout_12 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_12.setObjectName("horizontalLayout_12")
        self.Import = QtWidgets.QPushButton(self.centralwidget)
        self.Import.setObjectName("Import")
        self.horizontalLayout_12.addWidget(self.Import)
        self.Save = QtWidgets.QPushButton(self.centralwidget)
        self.Save.setObjectName("Save")
        self.horizontalLayout_12.addWidget(self.Save)
        self.verticalLayout_12.addLayout(self.horizontalLayout_12)
        self.horizontalLayout_11 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_11.setObjectName("horizontalLayout_11")
        self.verticalLayout_10 = QtWidgets.QVBoxLayout()
        self.verticalLayout_10.setObjectName("verticalLayout_10")
        self.label_1 = QtWidgets.QLabel(self.centralwidget)
        self.label_1.setObjectName("label_1")
        self.verticalLayout_10.addWidget(self.label_1)
        self.label_2 = QtWidgets.QLabel(self.centralwidget)
        self.label_2.setObjectName("label_2")
        self.verticalLayout_10.addWidget(self.label_2)
        self.label_3 = QtWidgets.QLabel(self.centralwidget)
        self.label_3.setObjectName("label_3")
        self.verticalLayout_10.addWidget(self.label_3)
        self.label_4 = QtWidgets.QLabel(self.centralwidget)
        self.label_4.setObjectName("label_4")
        self.verticalLayout_10.addWidget(self.label_4)
        self.horizontalLayout_11.addLayout(self.verticalLayout_10)
        self.verticalLayout_11 = QtWidgets.QVBoxLayout()
        self.verticalLayout_11.setObjectName("verticalLayout_11")
        self.Label_H = QtWidgets.QLabel(self.centralwidget)
        self.Label_H.setObjectName("Label_H")
        self.verticalLayout_11.addWidget(self.Label_H)
        self.Label_W = QtWidgets.QLabel(self.centralwidget)
        self.Label_W.setObjectName("Label_W")
        self.verticalLayout_11.addWidget(self.Label_W)
        self.Label_T = QtWidgets.QLabel(self.centralwidget)
        self.Label_T.setObjectName("Label_T")
        self.verticalLayout_11.addWidget(self.Label_T)
        self.Label_Type = QtWidgets.QLabel(self.centralwidget)
        self.Label_Type.setObjectName("Label_Type")
        self.verticalLayout_11.addWidget(self.Label_Type)
        self.horizontalLayout_11.addLayout(self.verticalLayout_11)
        self.verticalLayout_12.addLayout(self.horizontalLayout_11)
        self.verticalLayout_14.addLayout(self.verticalLayout_12)
        spacerItem3 = QtWidgets.QSpacerItem(20, 58, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_14.addItem(spacerItem3)
        self.horizontalLayout_14.addLayout(self.verticalLayout_14)
        self.line_13 = QtWidgets.QFrame(self.centralwidget)
        self.line_13.setFrameShape(QtWidgets.QFrame.VLine)
        self.line_13.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_13.setObjectName("line_13")
        self.horizontalLayout_14.addWidget(self.line_13)
        self.verticalLayout_13 = QtWidgets.QVBoxLayout()
        self.verticalLayout_13.setObjectName("verticalLayout_13")
        self.horizontalLayout_27 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_27.setObjectName("horizontalLayout_27")
        self.line_23 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_23.sizePolicy().hasHeightForWidth())
        self.line_23.setSizePolicy(sizePolicy)
        self.line_23.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_23.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_23.setObjectName("line_23")
        self.horizontalLayout_27.addWidget(self.line_23)
        self.text_3 = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.text_3.sizePolicy().hasHeightForWidth())
        self.text_3.setSizePolicy(sizePolicy)
        self.text_3.setObjectName("text_3")
        self.horizontalLayout_27.addWidget(self.text_3)
        self.line_24 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_24.sizePolicy().hasHeightForWidth())
        self.line_24.setSizePolicy(sizePolicy)
        self.line_24.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_24.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_24.setObjectName("line_24")
        self.horizontalLayout_27.addWidget(self.line_24)
        self.verticalLayout_13.addLayout(self.horizontalLayout_27)
        self.PicBefore = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.PicBefore.sizePolicy().hasHeightForWidth())
        self.PicBefore.setSizePolicy(sizePolicy)
        self.PicBefore.setText("")
        self.PicBefore.setObjectName("PicBefore")
        self.verticalLayout_13.addWidget(self.PicBefore)
        self.horizontalLayout_28 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_28.setObjectName("horizontalLayout_28")
        self.line_25 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_25.sizePolicy().hasHeightForWidth())
        self.line_25.setSizePolicy(sizePolicy)
        self.line_25.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_25.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_25.setObjectName("line_25")
        self.horizontalLayout_28.addWidget(self.line_25)
        self.text_4 = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.text_4.sizePolicy().hasHeightForWidth())
        self.text_4.setSizePolicy(sizePolicy)
        self.text_4.setObjectName("text_4")
        self.horizontalLayout_28.addWidget(self.text_4)
        self.line_26 = QtWidgets.QFrame(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.line_26.sizePolicy().hasHeightForWidth())
        self.line_26.setSizePolicy(sizePolicy)
        self.line_26.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_26.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_26.setObjectName("line_26")
        self.horizontalLayout_28.addWidget(self.line_26)
        self.verticalLayout_13.addLayout(self.horizontalLayout_28)
        self.PicAfter = QtWidgets.QLabel(self.centralwidget)
        sizePolicy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.PicAfter.sizePolicy().hasHeightForWidth())
        self.PicAfter.setSizePolicy(sizePolicy)
        self.PicAfter.setText("")
        self.PicAfter.setObjectName("PicAfter")
        self.verticalLayout_13.addWidget(self.PicAfter)
        self.verticalLayout_13.setStretch(1, 2)
        self.verticalLayout_13.setStretch(3, 2)
        self.horizontalLayout_14.addLayout(self.verticalLayout_13)
        self.line_15 = QtWidgets.QFrame(self.centralwidget)
        self.line_15.setFrameShape(QtWidgets.QFrame.VLine)
        self.line_15.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_15.setObjectName("line_15")
        self.horizontalLayout_14.addWidget(self.line_15)
        self.verticalLayout_15 = QtWidgets.QVBoxLayout()
        self.verticalLayout_15.setObjectName("verticalLayout_15")
        spacerItem4 = QtWidgets.QSpacerItem(20, 58, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_15.addItem(spacerItem4)
        self.verticalLayout = QtWidgets.QVBoxLayout()
        self.verticalLayout.setObjectName("verticalLayout")
        self.horizontalLayout = QtWidgets.QHBoxLayout()
        self.horizontalLayout.setObjectName("horizontalLayout")
        self.line = QtWidgets.QFrame(self.centralwidget)
        self.line.setFrameShape(QtWidgets.QFrame.HLine)
        self.line.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line.setObjectName("line")
        self.horizontalLayout.addWidget(self.line)
        self.text_1 = QtWidgets.QLabel(self.centralwidget)
        self.text_1.setObjectName("text_1")
        self.horizontalLayout.addWidget(self.text_1)
        self.line_2 = QtWidgets.QFrame(self.centralwidget)
        self.line_2.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_2.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_2.setObjectName("line_2")
        self.horizontalLayout.addWidget(self.line_2)
        self.verticalLayout.addLayout(self.horizontalLayout)
        self.horizontalLayout_2 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_2.setObjectName("horizontalLayout_2")
        self.Grayscale = QtWidgets.QPushButton(self.centralwidget)
        self.Grayscale.setObjectName("Grayscale")
        self.horizontalLayout_2.addWidget(self.Grayscale)
        self.Binarization = QtWidgets.QPushButton(self.centralwidget)
        self.Binarization.setObjectName("Binarization")
        self.horizontalLayout_2.addWidget(self.Binarization)
        self.verticalLayout.addLayout(self.horizontalLayout_2)
        self.verticalLayout_15.addLayout(self.verticalLayout)
        spacerItem5 = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_15.addItem(spacerItem5)
        self.verticalLayout_4 = QtWidgets.QVBoxLayout()
        self.verticalLayout_4.setObjectName("verticalLayout_4")
        self.horizontalLayout_4 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_4.setObjectName("horizontalLayout_4")
        self.line_3 = QtWidgets.QFrame(self.centralwidget)
        self.line_3.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_3.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_3.setObjectName("line_3")
        self.horizontalLayout_4.addWidget(self.line_3)
        self.text_2 = QtWidgets.QLabel(self.centralwidget)
        self.text_2.setObjectName("text_2")
        self.horizontalLayout_4.addWidget(self.text_2)
        self.line_4 = QtWidgets.QFrame(self.centralwidget)
        self.line_4.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_4.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_4.setObjectName("line_4")
        self.horizontalLayout_4.addWidget(self.line_4)
        self.verticalLayout_4.addLayout(self.horizontalLayout_4)
        self.horizontalLayout_3 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_3.setObjectName("horizontalLayout_3")
        self.verticalLayout_2 = QtWidgets.QVBoxLayout()
        self.verticalLayout_2.setObjectName("verticalLayout_2")
        self.Histogram = QtWidgets.QPushButton(self.centralwidget)
        self.Histogram.setObjectName("Histogram")
        self.verticalLayout_2.addWidget(self.Histogram)
        self.Mean = QtWidgets.QPushButton(self.centralwidget)
        self.Mean.setObjectName("Mean")
        self.verticalLayout_2.addWidget(self.Mean)
        self.LowPass = QtWidgets.QPushButton(self.centralwidget)
        self.LowPass.setObjectName("LowPass")
        self.verticalLayout_2.addWidget(self.LowPass)
        self.horizontalLayout_3.addLayout(self.verticalLayout_2)
        self.verticalLayout_3 = QtWidgets.QVBoxLayout()
        self.verticalLayout_3.setObjectName("verticalLayout_3")
        self.Equalize = QtWidgets.QPushButton(self.centralwidget)
        self.Equalize.setObjectName("Equalize")
        self.verticalLayout_3.addWidget(self.Equalize)
        self.Median = QtWidgets.QPushButton(self.centralwidget)
        self.Median.setObjectName("Median")
        self.verticalLayout_3.addWidget(self.Median)
        self.HighPass = QtWidgets.QPushButton(self.centralwidget)
        self.HighPass.setObjectName("HighPass")
        self.verticalLayout_3.addWidget(self.HighPass)
        self.horizontalLayout_3.addLayout(self.verticalLayout_3)
        self.verticalLayout_4.addLayout(self.horizontalLayout_3)
        self.verticalLayout_15.addLayout(self.verticalLayout_4)
        self.horizontalLayout_13 = QtWidgets.QHBoxLayout()
        self.horizontalLayout_13.setObjectName("horizontalLayout_13")
        self.line_11 = QtWidgets.QFrame(self.centralwidget)
        self.line_11.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_11.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_11.setObjectName("line_11")
        self.horizontalLayout_13.addWidget(self.line_11)
        self.text_8 = QtWidgets.QLabel(self.centralwidget)
        self.text_8.setObjectName("text_8")
        self.horizontalLayout_13.addWidget(self.text_8)
        self.line_12 = QtWidgets.QFrame(self.centralwidget)
        self.line_12.setFrameShape(QtWidgets.QFrame.HLine)
        self.line_12.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line_12.setObjectName("line_12")
        self.horizontalLayout_13.addWidget(self.line_12)
        self.verticalLayout_15.addLayout(self.horizontalLayout_13)
        self.pushButton_4 = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_4.setObjectName("pushButton_4")
        self.verticalLayout_15.addWidget(self.pushButton_4)
        spacerItem6 = QtWidgets.QSpacerItem(20, 298, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.verticalLayout_15.addItem(spacerItem6)
        self.horizontalLayout_14.addLayout(self.verticalLayout_15)
        self.horizontalLayout_15.addLayout(self.horizontalLayout_14)
        MainWindow.setCentralWidget(self.centralwidget)
        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.menubar.setGeometry(QtCore.QRect(0, 0, 1265, 33))
        self.menubar.setObjectName("menubar")
        MainWindow.setMenuBar(self.menubar)
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "基础图像处理工具"))
        self.text_6.setText(_translate("MainWindow", "形态学处理"))
        self.Corrosion.setText(_translate("MainWindow", "腐蚀运算"))
        self.Expansion.setText(_translate("MainWindow", "膨胀运算"))
        self.Open.setText(_translate("MainWindow", "开运算"))
        self.Close.setText(_translate("MainWindow", "闭运算"))
        self.text_7.setText(_translate("MainWindow", "边缘检测"))
        self.Roberts.setText(_translate("MainWindow", "Roberts算子"))
        self.Sobel.setText(_translate("MainWindow", "Sobel算子"))
        self.LoG.setText(_translate("MainWindow", "LoG算子"))
        self.Prewitt.setText(_translate("MainWindow", "Prewitt算子"))
        self.Laplacian.setText(_translate("MainWindow", "Laplacian算子"))
        self.Canny.setText(_translate("MainWindow", "Canny算子"))
        self.text_5.setText(_translate("MainWindow", "图像信息"))
        self.Import.setText(_translate("MainWindow", "导入"))
        self.Save.setText(_translate("MainWindow", "保存"))
        self.label_1.setText(_translate("MainWindow", "高度："))
        self.label_2.setText(_translate("MainWindow", "宽度："))
        self.label_3.setText(_translate("MainWindow", "通道数："))
        self.label_4.setText(_translate("MainWindow", "图片类型："))
        self.Label_H.setText(_translate("MainWindow", "0"))
        self.Label_W.setText(_translate("MainWindow", "0"))
        self.Label_T.setText(_translate("MainWindow", "0"))
        self.Label_Type.setText(_translate("MainWindow", "uint8"))
        self.text_3.setText(_translate("MainWindow", " 处理前"))
        self.text_4.setText(_translate("MainWindow", " 处理后"))
        self.text_1.setText(_translate("MainWindow", "基本处理"))
        self.Grayscale.setText(_translate("MainWindow", "灰度处理"))
        self.Binarization.setText(_translate("MainWindow", "二值化处理"))
        self.text_2.setText(_translate("MainWindow", "图像增强"))
        self.Histogram.setText(_translate("MainWindow", "灰度直方图"))
        self.Mean.setText(_translate("MainWindow", "均值滤波"))
        self.LowPass.setText(_translate("MainWindow", "低通滤波"))
        self.Equalize.setText(_translate("MainWindow", "均衡化"))
        self.Median.setText(_translate("MainWindow", "中值滤波"))
        self.HighPass.setText(_translate("MainWindow", "高通滤波"))


# ===================== 图像转换工具函数 =====================
def cvImgtoQtImg(cvImg):
    QtImgBuf = cv2.cvtColor(cvImg, cv2.COLOR_BGR2BGRA)
    QtImg = QImage(QtImgBuf.data, QtImgBuf.shape[1], QtImgBuf.shape[0], QImage.Format_RGB32)
    return QtImg

def QImage2CV(qimg):
    tmp = qimg
    cv_image = np.zeros((tmp.height(), tmp.width(), 3), dtype=np.uint8)
    for row in range(0, tmp.height()):
        for col in range(0, tmp.width()):
            r = qRed(tmp.pixel(col, row))
            g = qGreen(tmp.pixel(col, row))
            b = qBlue(tmp.pixel(col, row))
            cv_image[row, col, 0] = r
            cv_image[row, col, 1] = g
            cv_image[row, col, 2] = b
    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
    return cv_image

def QPixmap2cv(qtpixmap):
    try:
        qimg = qtpixmap.toImage()
        temp_shape = (qimg.height(), qimg.bytesPerLine() * 8 // qimg.depth())
        temp_shape += (4,)
        ptr = qimg.bits()
        ptr.setsize(qimg.byteCount())
        result = np.array(ptr, dtype=np.uint8).reshape(temp_shape)
        result = result[..., :3]
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    except Exception as e:
        traceback.print_exc()
    return result

def FFT2(img):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    res = 20 * np.log(np.abs(fshift))
    res = res - res.min()
    res = res / res.max() * 255
    res = np.array(res, np.uint8)
    plt.imshow(res)
    plt.axis('off')
    plt.savefig('Img.png', bbox_inches='tight', pad_inches=0.0)
    plt.close()
    result = cv2.imread('Img.png', 0)
    os.remove('Img.png')
    return result


# ===================== 主窗口逻辑类 =====================
class MyWindow(QMainWindow):
    def __init__(self, ui):
        super().__init__()
        self.ui = ui
        self.ui.setupUi(self)
        self.picpath = ''
        self.openfile_name = ''
        self.pixmapBefore = QPixmap()
        self.pixmapAfter = QPixmap()

        self.ui.PicBefore.setScaledContents(False)
        self.ui.PicBefore.setAlignment(Qt.AlignCenter)
        self.ui.PicAfter.setScaledContents(False)
        self.ui.PicAfter.setAlignment(Qt.AlignCenter)

        # 绑定所有图像处理按钮
        self.ui.Import.clicked.connect(lambda: self.Import())
        self.ui.Grayscale.clicked.connect(lambda: self.Grayscale())
        self.ui.Binarization.clicked.connect(lambda: self.Binarization())
        self.ui.Histogram.clicked.connect(lambda: self.Histogram())
        self.ui.Equalize.clicked.connect(lambda: self.Equalize())
        self.ui.Mean.clicked.connect(lambda: self.Mean())
        self.ui.Median.clicked.connect(lambda: self.Median())
        self.ui.LowPass.clicked.connect(lambda: self.Lowpass())
        self.ui.HighPass.clicked.connect(lambda: self.Highpass())
        self.ui.Roberts.clicked.connect(lambda: self.Roberts())
        self.ui.Prewitt.clicked.connect(lambda: self.Prewitt())
        self.ui.Sobel.clicked.connect(lambda: self.Sobel())
        self.ui.Corrosion.clicked.connect(lambda: self.Corrosion())
        self.ui.Expansion.clicked.connect(lambda: self.Expansion())
        self.ui.Open.clicked.connect(lambda: self.Open())
        self.ui.Close.clicked.connect(lambda: self.Close())
        self.ui.LoG.clicked.connect(lambda: self.LOG())
        self.ui.Laplacian.clicked.connect(lambda: self.Laplacian())
        self.ui.Canny.clicked.connect(lambda: self.Canny())
        self.ui.Save.clicked.connect(lambda: self.Save())
        # pushButton_4 深度学习按钮保留但不绑定功能

    def Import(self):
        self.openfile_name = QFileDialog.getOpenFileName(self, '选择文件', '', "Image Files (*.png *.jpg *.bmp)")[0]
        if not self.openfile_name:
            return
        try:
            self.pixmapBefore = QPixmap(self.openfile_name)
            if self.pixmapBefore.isNull():
                raise ValueError("无法加载图片文件")
            self.picpath = self.openfile_name
            cv_path = self.convert_path(self.picpath)
            image = cv2.imdecode(np.fromfile(cv_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法读取图片文件")
            self.ui.Label_H.setText(str(image.shape[0]))
            self.ui.Label_W.setText(str(image.shape[1]))
            self.ui.Label_T.setText(str(image.shape[2]))
            self.ui.Label_Type.setText(str(image.dtype))
            self.resizeImage(self.ui.PicBefore, self.pixmapBefore)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "错误", f"加载图片文件时出错: {e}")

    def Save(self):
        if self.pixmapAfter.isNull():
            QMessageBox.about(self, '保存失败', '没有已经处理完成的图片')
            return
        SaveName = QFileDialog.getSaveFileName(self, '选择文件', '', "Image Files (*.png *.jpg *.bmp)")[0]
        if not SaveName:
            return
        try:
            if type(self.pixmapAfter) == QImage:
                result = cv2.imwrite(SaveName, QImage2CV(self.pixmapAfter))
            else:
                result = cv2.imwrite(SaveName, QPixmap2cv(self.pixmapAfter))
            if result:
                QMessageBox.about(self, '保存成功', '保存成功')
            else:
                QMessageBox.about(self, '保存失败', '路径中不能含有中文和空格')
        except Exception as e:
            traceback.print_exc()

    def resizeImage(self, label, pixmap):
        if pixmap:
            label.setPixmap(pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self.resizeImage(self.ui.PicBefore, self.pixmapBefore)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)
        super(MyWindow, self).resizeEvent(event)

    def load_image(self):
        return cv2.imdecode(np.fromfile(self.picpath, dtype=np.uint8), cv2.IMREAD_COLOR)

    def check(self):
        if self.pixmapBefore.isNull():
            QMessageBox.about(self, '操作失败', '请先导入图片')
            return True
        img = self.load_image()
        if img is None:
            QMessageBox.about(self, '操作失败', '无法读取图片')
            return True
        return False

    def Grayscale(self):
        if self.check():
            return
        img = self.load_image()
        grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        qt_img = cvImgtoQtImg(grayImg)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Binarization(self):
        if self.check():
            return
        try:
            img = self.load_image()
            grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            qt_img = cvImgtoQtImg(cv2.threshold(grayImg, 127, 255, cv2.THRESH_BINARY)[1])
            self.pixmapAfter = QPixmap.fromImage(qt_img)
            self.resizeImage(self.ui.PicAfter, self.pixmapAfter)
        except Exception as e:
            traceback.print_exc()

    def Histogram(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 255])
        plt.plot(hist)
        plt.savefig('img.jpg')
        plt.close()
        self.pixmapAfter = QPixmap('img.jpg')
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)
        os.remove('img.jpg')

    def Equalize(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        res = cv2.equalizeHist(gray)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Mean(self):
        if self.check():
            return
        img = self.load_image()
        res = cv2.blur(img, (3, 5))
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Median(self):
        if self.check():
            return
        img = self.load_image()
        res = cv2.medianBlur(img, 5)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Roberts(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        kx = np.array([[-1, 0], [0, 1]], dtype=int)
        ky = np.array([[0, -1], [1, 0]], dtype=int)
        x = cv2.filter2D(binary, cv2.CV_16S, kx)
        y = cv2.filter2D(binary, cv2.CV_16S, ky)
        absX = cv2.convertScaleAbs(x)
        absY = cv2.convertScaleAbs(y)
        res = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Prewitt(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        kx = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
        ky = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
        x = cv2.filter2D(binary, -1, kx)
        y = cv2.filter2D(binary, -1, ky)
        absX = cv2.convertScaleAbs(x)
        absY = cv2.convertScaleAbs(y)
        res = cv2.addWeighted(absX,0.5,absY,0.5,0)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Sobel(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, binary = cv2.threshold(gray,127,255,cv2.THRESH_BINARY)
        sx = cv2.Sobel(binary,cv2.CV_16S,1,0)
        sy = cv2.Sobel(binary,cv2.CV_16S,0,1)
        absX = cv2.convertScaleAbs(sx)
        absY = cv2.convertScaleAbs(sy)
        res = cv2.addWeighted(absX,0.5,absY,0.5,0)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter, self.pixmapAfter)

    def Lowpass(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        h,w = gray.shape
        ch,cw = h//2,w//2
        mask = np.zeros_like(gray)
        mask[ch-50:ch+50,cw-50:cw+50] = 1
        fshift = fshift * mask
        ifft = np.fft.ifftshift(fshift)
        res = np.fft.ifft2(ifft)
        res = np.abs(res).astype(np.uint8)
        cv2.imwrite("img.jpg",res)
        self.pixmapAfter = QPixmap("img.jpg")
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)
        os.remove("img.jpg")

    def Highpass(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        h,w = gray.shape
        ch,cw = h//2,w//2
        fshift[ch-25:ch+25,cw-25:cw+25] = 0
        ifft = np.fft.ifftshift(fshift)
        res = np.fft.ifft2(ifft)
        res = np.abs(res).astype(np.uint8)
        cv2.imwrite("img.jpg",res)
        self.pixmapAfter = QPixmap("img.jpg")
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)
        os.remove("img.jpg")

    def Corrosion(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.erode(binary,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Expansion(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.dilate(binary,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Open(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Close(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        ret,binary = cv2.threshold(gray,55,255,cv2.THRESH_BINARY)
        binary = 255 - binary
        kernel = np.ones((3,3),np.uint8)
        res = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def LOG(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray,(3,3),1)
        log = cv2.Laplacian(blur,cv2.CV_16S,ksize=1)
        res = cv2.convertScaleAbs(log)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Laplacian(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray,cv2.CV_16S,ksize=3)
        res = cv2.convertScaleAbs(lap)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def Canny(self):
        if self.check():
            return
        img = self.load_image()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray,(7,7),1)
        res = cv2.Canny(blur,50,150)
        qt_img = cvImgtoQtImg(res)
        self.pixmapAfter = QPixmap.fromImage(qt_img)
        self.resizeImage(self.ui.PicAfter,self.pixmapAfter)

    def convert_path(self,path):
        return path.replace("/", "\\")


# ===================== 程序入口 =====================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = Ui_MainWindow()
    window = MyWindow(ui)
    window.show()
    sys.exit(app.exec_())
```

</details>
