from pathlib import Path
import json
from nine_grid_yolo import NineGridYoloRecognizer


def main():
    base_dir = Path(__file__).resolve().parent

    model_path = base_dir / "models" / "nine_grid_real_cls" / "weights" / "best.pt"
    image_path = base_dir / "test_images_real" / "nine_grid_real_001.jpg"
    label_path = base_dir / "test_images_real" / "labels.json"

    if not model_path.exists():
        print("错误：找不到真实图片模型 best.pt")
        print("请先运行 train_nine_grid_real.py")
        return

    if not image_path.exists():
        print("错误：找不到测试图片")
        print("请先运行 prepare_real_nine_grid_dataset.py")
        return

    target_class = None
    true_answer = None
    expected_count = None

    if label_path.exists():
        with open(label_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

        true_label = labels[0]
        target_class = true_label["target_class"]
        true_answer = true_label["answer"]
        expected_count = len(true_answer)

    recognizer = NineGridYoloRecognizer(str(model_path))

    result = recognizer.recognize(
        str(image_path),
        target_class=target_class,
        expected_count=expected_count
    )

    print("真实图片九宫格识别结果：")
    print(result)

    if true_answer is not None:
        print("\n标准答案：")
        print("目标类别：", target_class)
        print("答案格子：", true_answer)

        pred_answer = result["answer"]

        print("\n是否识别正确：", sorted(pred_answer) == sorted(true_answer))


if __name__ == "__main__":
    main()