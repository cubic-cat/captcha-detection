from pathlib import Path
import json
from math_yolo import MathYoloRecognizer


def main():
    base_dir = Path(__file__).resolve().parent

    model_path = base_dir / "models" / "math_detect" / "weights" / "best.pt"
    image_path = base_dir / "test_images" / "math_001.jpg"
    label_path = base_dir / "test_images" / "labels.json"

    if not model_path.exists():
        print("错误：找不到模型 best.pt，请先运行 train_math_yolo.py")
        return

    recognizer = MathYoloRecognizer(str(model_path))

    result = recognizer.recognize(str(image_path))

    print("计算题验证码识别结果：")
    print(result)

    if label_path.exists():
        with open(label_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

        true_label = labels[0]

        print("\n标准答案：")
        print("表达式：", true_label["expression"])
        print("答案：", true_label["answer"])

        print("\n是否识别正确：", result["answer"] == true_label["answer"])


if __name__ == "__main__":
    main()