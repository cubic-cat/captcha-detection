import cv2
import os
from collections import defaultdict
from ultralytics import YOLO


class NineGridYoloRecognizer:
    """
    九宫格验证码识别模块：YOLO 分类模型版本。

    输入：
        一张九宫格图片路径

    输出：
        需要选择的格子编号，例如 [1, 4, 7]
    """

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = YOLO(model_path)

    def split_grid(self, image):
        """
        把九宫格图片切成 9 个小格。

        编号方式：
        1 2 3
        4 5 6
        7 8 9
        """
        h, w = image.shape[:2]

        cell_h = h // 3
        cell_w = w // 3

        cells = []

        for row in range(3):
            for col in range(3):
                x1 = col * cell_w
                y1 = row * cell_h
                x2 = (col + 1) * cell_w
                y2 = (row + 1) * cell_h

                cell = image[y1:y2, x1:x2]
                cells.append(cell)

        return cells

    def save_cells(self, cells, output_dir="outputs_yolo"):
        """
        保存切出来的 9 个小格，方便检查。
        """
        os.makedirs(output_dir, exist_ok=True)

        for idx, cell in enumerate(cells):
            cell_id = idx + 1
            save_path = os.path.join(output_dir, f"cell_{cell_id}.jpg")
            cv2.imwrite(save_path, cell)

    def predict_cell_yolo(self, cell):
        """
        使用 YOLO 分类模型预测单个小格。
        """
        results = self.model.predict(cell, verbose=False)

        result = results[0]

        class_id = int(result.probs.top1)
        confidence = float(result.probs.top1conf)
        class_name = result.names[class_id]

        return class_name, confidence

    def recognize(self, image_path):
        """
        主识别函数。

        输入：
            image_path: 九宫格图片路径

        输出：
            dict: 统一格式识别结果
        """
        image = cv2.imread(image_path)

        if image is None:
            return {
                "type_id": 10,
                "type_name": "nine_grid",
                "success": False,
                "answer": [],
                "confidence": 0.0,
                "message": "image read failed"
            }

        # 1. 切成 9 个格子
        cells = self.split_grid(image)

        # 2. 保存切图结果，方便检查
        self.save_cells(cells)

        # 3. 用 YOLO 分类每个小格
        class_to_cells = defaultdict(list)
        cell_predictions = []

        for idx, cell in enumerate(cells):
            cell_id = idx + 1

            pred_class, confidence = self.predict_cell_yolo(cell)

            cell_predictions.append({
                "cell_id": cell_id,
                "class": pred_class,
                "confidence": round(confidence, 4)
            })

            class_to_cells[pred_class].append((cell_id, confidence))

        # 4. 找出出现至少 3 次的类别
        best_class = None
        best_items = []
        best_score = -1

        for cls, items in class_to_cells.items():
            if len(items) >= 3:
                items = sorted(items, key=lambda x: x[1], reverse=True)
                top3 = items[:3]
                score = sum(conf for _, conf in top3) / 3

                if score > best_score:
                    best_score = score
                    best_class = cls
                    best_items = top3

        # 5. 如果没有任何类别出现 3 次
        if best_class is None:
            return {
                "type_id": 10,
                "type_name": "nine_grid",
                "success": False,
                "answer": [],
                "confidence": 0.0,
                "cell_predictions": cell_predictions,
                "message": "no repeated class found"
            }

        # 6. 输出答案
        answer = [cell_id for cell_id, _ in best_items]
        answer = sorted(answer)

        return {
            "type_id": 10,
            "type_name": "nine_grid",
            "success": True,
            "answer": answer,
            "confidence": round(best_score, 4),
            "cell_predictions": cell_predictions,
            "message": f"recognized class: {best_class}"
        }