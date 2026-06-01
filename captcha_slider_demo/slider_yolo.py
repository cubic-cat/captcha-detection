import cv2
from ultralytics import YOLO


class SliderYoloRecognizer:
    """
    滑块验证码缺口定位模块：YOLO 检测版。

    输入：
        滑块验证码图片路径

    输出：
        缺口中心点坐标、检测框、置信度
    """

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = YOLO(model_path)

    def detect_gap_yolo(self, image):
        """
        使用 YOLO 检测模型检测缺口位置。

        返回：
            gap_box: [x1, y1, x2, y2]
            confidence: 置信度
        """
        results = self.model.predict(
            source=image,
            conf=0.25,
            verbose=False
        )

        result = results[0]

        if len(result.boxes) == 0:
            return None, 0.0

        boxes = result.boxes

        # 取置信度最高的检测框
        best_idx = int(boxes.conf.argmax())

        box = boxes.xyxy[best_idx].tolist()
        confidence = float(boxes.conf[best_idx])

        x1, y1, x2, y2 = box

        gap_box = [
            int(x1),
            int(y1),
            int(x2),
            int(y2)
        ]

        return gap_box, confidence

    def recognize(self, image_path):
        """
        主识别函数。

        输入：
            image_path: 滑块验证码图片路径

        输出：
            dict: 统一格式的识别结果
        """
        image = cv2.imread(image_path)

        if image is None:
            return {
                "type_id": 1,
                "type_name": "slider",
                "success": False,
                "answer": None,
                "confidence": 0.0,
                "message": "image read failed"
            }

        gap_box, confidence = self.detect_gap_yolo(image)

        if gap_box is None:
            return {
                "type_id": 1,
                "type_name": "slider",
                "success": False,
                "answer": None,
                "confidence": 0.0,
                "message": "gap not found"
            }

        x1, y1, x2, y2 = gap_box

        target_x = int((x1 + x2) / 2)
        target_y = int((y1 + y2) / 2)

        return {
            "type_id": 1,
            "type_name": "slider",
            "success": True,
            "answer": {
                "target_x": target_x,
                "target_y": target_y,
                "box": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }
            },
            "confidence": round(confidence, 4),
            "message": "gap detected"
        }