from pathlib import Path
import json
from nine_grid_yolo import NineGridYoloRecognizer


def main():
    base_dir = Path(__file__).resolve().parent

    model_path = base_dir / "models" / "nine_grid_real_cls" / "weights" / "best.pt"
    test_dir = base_dir / "test_images_real"
    label_path = test_dir / "labels.json"

    if not model_path.exists():
        print("错误：找不到模型文件：", model_path)
        return

    if not label_path.exists():
        print("错误：找不到标签文件：", label_path)
        return

    with open(label_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    recognizer = NineGridYoloRecognizer(str(model_path))

    total = 0
    correct = 0
    confidence_sum = 0.0

    error_cases = []

    for item in labels:
        image_name = item["image"]
        target_class = item["target_class"]
        true_answer = sorted(item["answer"])
        expected_count = len(true_answer)

        image_path = test_dir / image_name

        if not image_path.exists():
            print("跳过，图片不存在：", image_path)
            continue

        result = recognizer.recognize(
            str(image_path),
            target_class=target_class,
            expected_count=expected_count
        )

        pred_answer = sorted(result["answer"])
        is_correct = pred_answer == true_answer

        total += 1

        if is_correct:
            correct += 1
        else:
            error_cases.append({
                "image": image_name,
                "target_class": target_class,
                "true_answer": true_answer,
                "pred_answer": pred_answer,
                "confidence": result["confidence"],
                "message": result["message"],
                "cell_predictions": result["cell_predictions"]
            })

        confidence_sum += result["confidence"]

        print(
            f"[{total:03d}] {image_name} | "
            f"target={target_class} | "
            f"pred={pred_answer} | "
            f"true={true_answer} | "
            f"correct={is_correct} | "
            f"conf={result['confidence']}"
        )

    accuracy = correct / total if total > 0 else 0.0
    avg_confidence = confidence_sum / total if total > 0 else 0.0

    print("\n========== 批量评估结果 ==========")
    print("测试总数：", total)
    print("正确数量：", correct)
    print("错误数量：", total - correct)
    print(f"准确率：{accuracy * 100:.2f}%")
    print(f"平均置信度：{avg_confidence:.4f}")

    result_summary = {
        "total": total,
        "correct": correct,
        "wrong": total - correct,
        "accuracy": round(accuracy, 4),
        "avg_confidence": round(avg_confidence, 4),
        "error_cases": error_cases
    }

    save_path = base_dir / "nine_grid_eval_result.json"

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result_summary, f, ensure_ascii=False, indent=2)

    print("\n评估结果已保存：", save_path)

    if len(error_cases) > 0:
        print("\n错误样本：")
        for case in error_cases:
            print(
                case["image"],
                "| target:",
                case["target_class"],
                "| true:",
                case["true_answer"],
                "| pred:",
                case["pred_answer"]
            )


if __name__ == "__main__":
    main()