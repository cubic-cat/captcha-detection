from pathlib import Path
import json
from math_yolo import MathYoloRecognizer


def main():
    base_dir = Path(__file__).resolve().parent

    model_path = base_dir / "models" / "math_detect" / "weights" / "best.pt"
    test_dir = base_dir / "test_images"
    label_path = test_dir / "labels.json"

    if not model_path.exists():
        print("错误：找不到模型 best.pt，请先运行 train_math_yolo.py")
        return

    if not label_path.exists():
        print("错误：找不到 labels.json，请先运行 generate_math_dataset.py")
        return

    with open(label_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    recognizer = MathYoloRecognizer(str(model_path))

    total = 0
    correct_answer = 0
    correct_expression = 0
    confidence_sum = 0.0

    error_cases = []

    for item in labels:
        image_name = item["image"]
        true_expression = item["expression"]
        true_answer = item["answer"]

        image_path = test_dir / image_name

        if not image_path.exists():
            print("跳过，图片不存在：", image_path)
            continue

        result = recognizer.recognize(str(image_path))

        pred_expression = result["expression"]
        pred_answer = result["answer"]

        expression_ok = pred_expression == true_expression
        answer_ok = pred_answer == true_answer

        total += 1

        if expression_ok:
            correct_expression += 1

        if answer_ok:
            correct_answer += 1
        else:
            error_cases.append({
                "image": image_name,
                "true_expression": true_expression,
                "pred_expression": pred_expression,
                "true_answer": true_answer,
                "pred_answer": pred_answer,
                "confidence": result["confidence"],
                "message": result["message"],
                "detections": result["detections"]
            })

        confidence_sum += result["confidence"]

        print(
            f"[{total:03d}] {image_name} | "
            f"expr_pred={pred_expression} | expr_true={true_expression} | "
            f"answer_pred={pred_answer} | answer_true={true_answer} | "
            f"correct={answer_ok} | conf={result['confidence']}"
        )

    expr_acc = correct_expression / total if total > 0 else 0.0
    answer_acc = correct_answer / total if total > 0 else 0.0
    avg_conf = confidence_sum / total if total > 0 else 0.0

    print("\n========== 批量评估结果 ==========")
    print("测试总数：", total)
    print("表达式识别正确数：", correct_expression)
    print("答案计算正确数：", correct_answer)
    print("错误数量：", total - correct_answer)
    print(f"表达式准确率：{expr_acc * 100:.2f}%")
    print(f"答案准确率：{answer_acc * 100:.2f}%")
    print(f"平均置信度：{avg_conf:.4f}")

    summary = {
        "total": total,
        "correct_expression": correct_expression,
        "correct_answer": correct_answer,
        "wrong": total - correct_answer,
        "expression_accuracy": round(expr_acc, 4),
        "answer_accuracy": round(answer_acc, 4),
        "avg_confidence": round(avg_conf, 4),
        "error_cases": error_cases
    }

    save_path = base_dir / "math_eval_result.json"

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n评估结果已保存：", save_path)

    if len(error_cases) > 0:
        print("\n错误样本：")
        for case in error_cases:
            print(
                case["image"],
                "| true expr:",
                case["true_expression"],
                "| pred expr:",
                case["pred_expression"],
                "| true answer:",
                case["true_answer"],
                "| pred answer:",
                case["pred_answer"]
            )


if __name__ == "__main__":
    main()