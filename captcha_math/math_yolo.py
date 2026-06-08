import cv2
from ultralytics import YOLO


CLASS_TO_TOKEN = {
    "num0": "0",
    "num1": "1",
    "num2": "2",
    "num3": "3",
    "num4": "4",
    "num5": "5",
    "num6": "6",
    "num7": "7",
    "num8": "8",
    "num9": "9",

    "cn0": "0",
    "cn1": "1",
    "cn2": "2",
    "cn3": "3",
    "cn4": "4",
    "cn5": "5",
    "cn6": "6",
    "cn7": "7",
    "cn8": "8",
    "cn9": "9",

    "plus": "+",
    "minus": "-",
    "times": "x"
}


OPERATORS = ["+", "-", "x"]


class MathYoloRecognizer:
    """
    计算题验证码识别模块：YOLO 检测版。

    支持：
    - 阿拉伯数字：12+3、8x15、23-9
    - 中文单数字：三+五、七x二、九-四

    当前表达式结构：
        number operator number
    """

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = YOLO(model_path)

    def detect_symbols(self, image):
        results = self.model.predict(
            source=image,
            conf=0.25,
            verbose=False
        )

        result = results[0]

        detections = []

        if len(result.boxes) == 0:
            return detections

        boxes = result.boxes

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i])
            class_name = result.names[cls_id]
            confidence = float(boxes.conf[i])

            x1, y1, x2, y2 = boxes.xyxy[i].tolist()

            token = CLASS_TO_TOKEN.get(class_name, "?")

            detections.append({
                "class": class_name,
                "token": token,
                "confidence": round(confidence, 4),
                "box": {
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2)
                },
                "center_x": float((x1 + x2) / 2)
            })

        return detections

    def build_expression(self, detections):
        """
        根据检测框 x 坐标排序，拼出表达式。

        支持：
            数字串 + 一个运算符 + 数字串
        """
        if len(detections) < 3:
            return None, []

        detections = [
            item for item in detections
            if item["confidence"] >= 0.25
        ]

        if len(detections) < 3:
            return None, detections

        detections = sorted(detections, key=lambda x: x["center_x"])

        tokens = [item["token"] for item in detections]

        op_positions = [
            idx for idx, token in enumerate(tokens)
            if token in OPERATORS
        ]

        if len(op_positions) != 1:
            return None, detections

        op_idx = op_positions[0]

        left_tokens = tokens[:op_idx]
        op = tokens[op_idx]
        right_tokens = tokens[op_idx + 1:]

        if len(left_tokens) == 0 or len(right_tokens) == 0:
            return None, detections

        if not all(token.isdigit() for token in left_tokens):
            return None, detections

        if not all(token.isdigit() for token in right_tokens):
            return None, detections

        left_num = "".join(left_tokens)
        right_num = "".join(right_tokens)

        expression = left_num + op + right_num

        return expression, detections

    def calculate_expression(self, expression):
        if expression is None:
            return None

        op = None

        for candidate in OPERATORS:
            if candidate in expression:
                op = candidate
                break

        if op is None:
            return None

        parts = expression.split(op)

        if len(parts) != 2:
            return None

        left, right = parts

        if not left.isdigit() or not right.isdigit():
            return None

        a = int(left)
        b = int(right)

        if op == "+":
            return a + b

        if op == "-":
            return a - b

        if op == "x":
            return a * b

        return None

    def recognize(self, image_path):
        image = cv2.imread(image_path)

        if image is None:
            return {
                "type_id": 19,
                "type_name": "math_captcha",
                "success": False,
                "expression": None,
                "answer": None,
                "confidence": 0.0,
                "detections": [],
                "message": "image read failed"
            }

        detections = self.detect_symbols(image)

        expression, used_detections = self.build_expression(detections)

        answer = self.calculate_expression(expression)

        if expression is None or answer is None:
            return {
                "type_id": 19,
                "type_name": "math_captcha",
                "success": False,
                "expression": expression,
                "answer": None,
                "confidence": 0.0,
                "detections": detections,
                "message": "expression parse failed"
            }

        confidences = [item["confidence"] for item in used_detections]
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        return {
            "type_id": 19,
            "type_name": "math_captcha",
            "success": True,
            "expression": expression,
            "answer": answer,
            "confidence": round(avg_conf, 4),
            "detections": used_detections,
            "message": "calculated"
        }