import cv2
import os
from collections import defaultdict
from ultralytics import YOLO


class NineGridYoloRecognizer:
    """
    九宫格验证码识别模块：YOLO 分类模型版本。

    支持三种能力：
    1. target_class + expected_count 模式：
       已知目标类别和目标数量时，按目标类别概率选 top-k 个格子。
       这是当前真实图片九宫格测试中最推荐的模式。

    2. target_class 模式：
       已知目标类别，但不知道目标数量时，根据目标类别概率阈值筛选格子。

    3. repeated_class 模式：
       不指定目标类别时，自动找出现次数不少于 3 次的类别。
    """

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = YOLO(model_path)

    def crop_grid_region(self, image, grid_bbox):
        """
        根据 grid_bbox 裁剪九宫格区域。

        grid_bbox 格式：
            [x1, y1, x2, y2]

        如果 grid_bbox 为 None，则默认整张图片就是九宫格。
        """
        if grid_bbox is None:
            return image

        h, w = image.shape[:2]

        x1, y1, x2, y2 = grid_bbox

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(w, int(x2))
        y2 = min(h, int(y2))

        if x2 <= x1 or y2 <= y1:
            return None

        return image[y1:y2, x1:x2]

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
        保存切出来的 9 个小格，主要用于调试。
        """
        os.makedirs(output_dir, exist_ok=True)

        for idx, cell in enumerate(cells):
            cell_id = idx + 1
            save_path = os.path.join(output_dir, f"cell_{cell_id}.jpg")
            cv2.imwrite(save_path, cell)

    def predict_cell_yolo(self, cell):
        """
        使用 YOLO 分类模型预测单个小格。

        返回：
            top1_class: 最高概率类别
            top1_confidence: 最高类别置信度
            probs_dict: 所有类别的概率
        """
        results = self.model.predict(cell, verbose=False)
        result = results[0]

        class_id = int(result.probs.top1)
        top1_confidence = float(result.probs.top1conf)
        top1_class = result.names[class_id]

        probs_tensor = result.probs.data
        probs_list = probs_tensor.detach().cpu().numpy().tolist()

        probs_dict = {}

        for idx, prob in enumerate(probs_list):
            class_name = result.names[idx]
            probs_dict[class_name] = float(prob)

        return top1_class, top1_confidence, probs_dict

    def decide_by_target_class(
        self,
        cell_predictions,
        target_class,
        expected_count=None,
        min_conf=0.5
    ):
        """
        根据目标类别决策。

        如果 expected_count 不为空：
            选择 target_class 概率最高的 expected_count 个格子。

        如果 expected_count 为空：
            选择 target_class 概率大于 min_conf 的格子。
        """
        target_class = target_class.lower()

        scored_cells = []

        for item in cell_predictions:
            probs = item.get("probs", {})

            target_score = 0.0

            for cls_name, prob in probs.items():
                if cls_name.lower() == target_class:
                    target_score = prob
                    break

            scored_cells.append({
                "cell_id": item["cell_id"],
                "target_score": target_score,
                "top1_class": item["class"],
                "top1_confidence": item["confidence"]
            })

        if expected_count is not None:
            scored_cells = sorted(
                scored_cells,
                key=lambda x: x["target_score"],
                reverse=True
            )

            selected = scored_cells[:expected_count]

            answer = sorted([item["cell_id"] for item in selected])
            confidences = [item["target_score"] for item in selected]

            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

            return {
                "success": len(answer) > 0,
                "answer": answer,
                "confidence": round(avg_conf, 4),
                "message": f"recognized target class by top-{expected_count}: {target_class}"
            }

        answer = []
        confidences = []

        for item in scored_cells:
            if item["target_score"] >= min_conf:
                answer.append(item["cell_id"])
                confidences.append(item["target_score"])

        if len(answer) == 0:
            return {
                "success": False,
                "answer": [],
                "confidence": 0.0,
                "message": f"target class not found: {target_class}"
            }

        avg_conf = sum(confidences) / len(confidences)

        return {
            "success": True,
            "answer": sorted(answer),
            "confidence": round(avg_conf, 4),
            "message": f"recognized target class: {target_class}"
        }

    def decide_by_repeated_class(self, cell_predictions):
        """
        自动聚合模式：
        不知道目标类别时，自动找出现次数不少于 3 次的类别。
        """
        class_to_cells = defaultdict(list)

        for item in cell_predictions:
            class_to_cells[item["class"]].append(
                (item["cell_id"], item["confidence"])
            )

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

        if best_class is None:
            return {
                "success": False,
                "answer": [],
                "confidence": 0.0,
                "message": "no repeated class found"
            }

        answer = [cell_id for cell_id, _ in best_items]

        return {
            "success": True,
            "answer": sorted(answer),
            "confidence": round(best_score, 4),
            "message": f"recognized class: {best_class}"
        }

    def recognize(
        self,
        image_path,
        target_class=None,
        expected_count=None,
        grid_bbox=None,
        min_conf=0.5,
        save_debug_cells=False
    ):
        """
        主识别函数。

        参数：
            image_path: 九宫格图片路径
            target_class: 目标类别，例如 cat、dog、automobile
            expected_count: 目标类别预计出现数量，例如 3
            grid_bbox: 九宫格区域坐标 [x1, y1, x2, y2]
            min_conf: 没有 expected_count 时使用的最低置信度阈值
            save_debug_cells: 是否保存切出来的 9 个小格

        返回：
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
                "cell_predictions": [],
                "message": "image read failed"
            }

        grid_image = self.crop_grid_region(image, grid_bbox)

        if grid_image is None:
            return {
                "type_id": 10,
                "type_name": "nine_grid",
                "success": False,
                "answer": [],
                "confidence": 0.0,
                "cell_predictions": [],
                "message": "invalid grid_bbox"
            }

        cells = self.split_grid(grid_image)

        if save_debug_cells:
            self.save_cells(cells)

        cell_predictions = []

        for idx, cell in enumerate(cells):
            cell_id = idx + 1

            top1_class, top1_confidence, probs_dict = self.predict_cell_yolo(cell)

            rounded_probs = {
                cls_name: round(prob, 4)
                for cls_name, prob in probs_dict.items()
            }

            cell_predictions.append({
                "cell_id": cell_id,
                "class": top1_class,
                "confidence": round(top1_confidence, 4),
                "probs": rounded_probs
            })

        if target_class is not None:
            decision = self.decide_by_target_class(
                cell_predictions,
                target_class=target_class,
                expected_count=expected_count,
                min_conf=min_conf
            )
            decision_mode = "target_class"
        else:
            decision = self.decide_by_repeated_class(cell_predictions)
            decision_mode = "repeated_class"

        return {
            "type_id": 10,
            "type_name": "nine_grid",
            "success": decision["success"],
            "answer": decision["answer"],
            "confidence": decision["confidence"],
            "target_class": target_class,
            "expected_count": expected_count,
            "decision_mode": decision_mode,
            "grid_bbox": grid_bbox,
            "cell_predictions": cell_predictions,
            "message": decision["message"]
        }