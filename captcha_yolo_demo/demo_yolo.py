from pathlib import Path
from nine_grid_yolo import NineGridYoloRecognizer


def main():
    # 当前文件所在目录，也就是 captcha_yolo_demo
    base_dir = Path(__file__).resolve().parent

    model_path = base_dir / "models" / "nine_grid_cls" / "weights" / "best.pt"
    image_path = base_dir / "test_images" / "nine_grid_001.jpg"

    recognizer = NineGridYoloRecognizer(str(model_path))

    result = recognizer.recognize(str(image_path))

    print("YOLO 九宫格识别结果：")
    print(result)


if __name__ == "__main__":
    main()