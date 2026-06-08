import os
import cv2
import json
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CLASS_NAMES = [
    "num0", "num1", "num2", "num3", "num4",
    "num5", "num6", "num7", "num8", "num9",
    "cn0", "cn1", "cn2", "cn3", "cn4",
    "cn5", "cn6", "cn7", "cn8", "cn9",
    "plus", "minus", "times"
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

DIGIT_TO_CN = {
    "0": "零",
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
}

CN_TO_DIGIT = {v: k for k, v in DIGIT_TO_CN.items()}


def make_dirs():
    dirs = [
        "datasets/math_detect/images/train",
        "datasets/math_detect/images/val",
        "datasets/math_detect/labels/train",
        "datasets/math_detect/labels/val",
        "test_images"
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)


def find_chinese_font():
    """
    自动寻找 Windows 常见中文字体。
    如果找不到，中文可能显示异常。
    """
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return None


def token_to_class_name(token):
    """
    token 可能是：
    - 阿拉伯数字：0~9
    - 中文数字：零一二三四五六七八九
    - 运算符：+ - x
    """
    if token.isdigit():
        return f"num{token}"

    if token in CN_TO_DIGIT:
        digit = CN_TO_DIGIT[token]
        return f"cn{digit}"

    if token == "+":
        return "plus"

    if token == "-":
        return "minus"

    if token == "x":
        return "times"

    raise ValueError(f"Unknown token: {token}")


def calculate_answer(a, op, b):
    if op == "+":
        return a + b

    if op == "-":
        return a - b

    if op == "x":
        return a * b

    raise ValueError(f"Unknown operator: {op}")


def generate_expression():
    """
    生成两类表达式：

    1. 阿拉伯数字表达式：
       支持一位数和两位数，如 12+3、8x15、23-9

    2. 中文数字表达式：
       当前先支持中文单数字，如 三+五、七x二、九-四

    返回：
        tokens: 画在图上的字符列表
        expression: 归一化表达式，用阿拉伯数字表示，例如 3+5
        display_expression: 图像中显示的表达式，例如 三+五
        answer: 计算结果
    """
    use_chinese = random.random() < 0.35

    op = random.choice(["+", "-", "x"])

    if use_chinese:
        a = random.randint(0, 9)
        b = random.randint(0, 9)

        if op == "-" and a < b:
            a, b = b, a

        answer = calculate_answer(a, op, b)

        a_text = DIGIT_TO_CN[str(a)]
        b_text = DIGIT_TO_CN[str(b)]

        tokens = [a_text, op, b_text]

        expression = f"{a}{op}{b}"
        display_expression = f"{a_text}{op}{b_text}"

        return tokens, expression, display_expression, answer

    # 阿拉伯数字模式，支持一位数和两位数
    a = random.randint(0, 99)
    b = random.randint(0, 99)

    if op == "x":
        a = random.randint(0, 20)
        b = random.randint(0, 20)

    if op == "-" and a < b:
        a, b = b, a

    answer = calculate_answer(a, op, b)

    expression = f"{a}{op}{b}"
    display_expression = expression

    tokens = list(str(a)) + [op] + list(str(b))

    return tokens, expression, display_expression, answer


def add_background(image):
    """
    加强色彩干扰：
    - 彩色浅背景
    - 噪声点
    - 彩色干扰线
    - 随机圆点/小矩形
    """
    h, w = image.shape[:2]

    # 轻微彩色底色
    base_color = np.array([
        random.randint(220, 255),
        random.randint(220, 255),
        random.randint(220, 255)
    ], dtype=np.uint8)

    image[:] = base_color

    # 彩色噪声点
    for _ in range(random.randint(150, 350)):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)

        color = (
            random.randint(80, 255),
            random.randint(80, 255),
            random.randint(80, 255)
        )

        image[y, x] = color

    # 彩色干扰线
    for _ in range(random.randint(4, 10)):
        x1 = random.randint(0, w - 1)
        y1 = random.randint(0, h - 1)
        x2 = random.randint(0, w - 1)
        y2 = random.randint(0, h - 1)

        color = (
            random.randint(60, 230),
            random.randint(60, 230),
            random.randint(60, 230)
        )

        thickness = random.choice([1, 1, 2])
        cv2.line(image, (x1, y1), (x2, y2), color, thickness)

    # 彩色小圆点
    for _ in range(random.randint(3, 8)):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        r = random.randint(2, 6)

        color = (
            random.randint(80, 240),
            random.randint(80, 240),
            random.randint(80, 240)
        )

        cv2.circle(image, (x, y), r, color, -1)

    return image


def draw_ascii_token(image, token, x, y, font_scale, thickness):
    """
    使用 OpenCV 绘制阿拉伯数字和运算符。
    """
    display_token = "*" if token == "x" else token

    font = cv2.FONT_HERSHEY_SIMPLEX

    # 字符颜色随机，不只用黑色
    color = (
        random.randint(0, 120),
        random.randint(0, 120),
        random.randint(0, 120)
    )

    y = y + random.randint(-7, 7)

    (text_w, text_h), baseline = cv2.getTextSize(
        display_token,
        font,
        font_scale,
        thickness
    )

    cv2.putText(
        image,
        display_token,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )

    x1 = x
    y1 = y - text_h
    x2 = x + text_w
    y2 = y + baseline

    pad = 5
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(image.shape[1] - 1, x2 + pad)
    y2 = min(image.shape[0] - 1, y2 + pad)

    return [x1, y1, x2, y2]


def draw_chinese_token(image, token, x, y, font_size, font_path):
    """
    使用 PIL 绘制中文数字。
    返回边界框。
    """
    if font_path is None:
        raise RuntimeError(
            "没有找到中文字体，请检查 Windows 字体路径，例如 C:/Windows/Fonts/msyh.ttc"
        )

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)

    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(font_path, font_size)

    # PIL 中 y 表示左上角，这里让它上下随机抖动
    y_top = y - font_size + random.randint(-5, 5)

    color = (
        random.randint(0, 120),
        random.randint(0, 120),
        random.randint(0, 120)
    )

    draw.text((x, y_top), token, font=font, fill=color)

    bbox = draw.textbbox((x, y_top), token, font=font)
    x1, y1, x2, y2 = bbox

    pad = 5
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(image.shape[1] - 1, x2 + pad)
    y2 = min(image.shape[0] - 1, y2 + pad)

    image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    image[:] = image_bgr

    return [x1, y1, x2, y2]


def draw_token(image, token, x, y, font_scale, thickness, font_path):
    """
    根据 token 类型选择绘制方式。
    """
    if token in CN_TO_DIGIT:
        font_size = random.randint(36, 46)
        return draw_chinese_token(image, token, x, y, font_size, font_path)

    return draw_ascii_token(image, token, x, y, font_scale, thickness)


def save_yolo_label(label_path, boxes, image_w, image_h):
    with open(label_path, "w", encoding="utf-8") as f:
        for class_name, box in boxes:
            class_id = CLASS_TO_ID[class_name]

            x1, y1, x2, y2 = box

            x_center = ((x1 + x2) / 2) / image_w
            y_center = ((y1 + y2) / 2) / image_h
            box_w = (x2 - x1) / image_w
            box_h = (y2 - y1) / image_h

            f.write(
                f"{class_id} {x_center:.6f} {y_center:.6f} "
                f"{box_w:.6f} {box_h:.6f}\n"
            )


def generate_one_image(index, split, font_path, save_test=False):
    width = 320
    height = 110

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image = add_background(image)

    tokens, expression, display_expression, answer = generate_expression()

    font_scale = random.uniform(1.0, 1.35)
    thickness = random.choice([2, 2, 3])

    start_x = random.randint(18, 35)
    base_y = random.randint(68, 82)

    x = start_x
    boxes = []

    for token in tokens:
        box = draw_token(image, token, x, base_y, font_scale, thickness, font_path)
        class_name = token_to_class_name(token)
        boxes.append((class_name, box))

        # 根据字符类型设置间距
        if token in CN_TO_DIGIT:
            x += random.randint(38, 50)
        elif token.isdigit():
            x += random.randint(25, 35)
        else:
            x += random.randint(34, 46)

    # 轻微模糊
    if random.random() < 0.4:
        image = cv2.GaussianBlur(image, (3, 3), 0)

    if save_test:
        image_name = f"math_{index:03d}.jpg"
        image_path = f"test_images/{image_name}"

        cv2.imwrite(image_path, image)

        return {
            "image": image_name,
            "expression": expression,
            "display_expression": display_expression,
            "answer": answer,
            "tokens": tokens
        }

    image_name = f"math_{index:04d}.jpg"
    label_name = f"math_{index:04d}.txt"

    image_path = f"datasets/math_detect/images/{split}/{image_name}"
    label_path = f"datasets/math_detect/labels/{split}/{label_name}"

    cv2.imwrite(image_path, image)
    save_yolo_label(label_path, boxes, width, height)

    return None


def write_yaml():
    names_lines = ""

    for idx, name in enumerate(CLASS_NAMES):
        names_lines += f"  {idx}: {name}\n"

    yaml_content = f"""path: datasets/math_detect
train: images/train
val: images/val

names:
{names_lines}
"""

    with open("datasets/math_detect/data.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_content)


def main():
    make_dirs()

    font_path = find_chinese_font()

    if font_path is None:
        print("警告：没有找到中文字体，中文数字可能无法正常生成。")
    else:
        print("使用中文字体：", font_path)

    train_num = 6000
    val_num = 1200
    test_num = 300

    for i in range(train_num):
        generate_one_image(i, "train", font_path)

    for i in range(val_num):
        generate_one_image(i, "val", font_path)

    test_labels = []

    for i in range(1, test_num + 1):
        item = generate_one_image(i, "test", font_path, save_test=True)
        test_labels.append(item)

    with open("test_images/labels.json", "w", encoding="utf-8") as f:
        json.dump(test_labels, f, ensure_ascii=False, indent=2)

    write_yaml()

    print("增强版计算题验证码数据集生成完成！")
    print("训练集：", train_num)
    print("验证集：", val_num)
    print("测试集：", test_num)
    print("类别：", CLASS_NAMES)
    print("测试标签：test_images/labels.json")


if __name__ == "__main__":
    main()