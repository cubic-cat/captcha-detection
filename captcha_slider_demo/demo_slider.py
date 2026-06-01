from pathlib import Path
from slider_yolo import SliderYoloRecognizer


def main():
    base_dir = Path(__file__).resolve().parent

    model_path = base_dir / "models" / "slider_detect" / "weights" / "best.pt"
    image_path = base_dir / "test_images" / "slider_001.jpg"

    recognizer = SliderYoloRecognizer(str(model_path))

    result = recognizer.recognize(str(image_path))

    print("滑块识别结果：")
    print(result)


if __name__ == "__main__":
    main()