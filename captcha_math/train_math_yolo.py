from pathlib import Path
from ultralytics import YOLO


def main():
    base_dir = Path(__file__).resolve().parent

    dataset_dir = base_dir / "datasets" / "math_detect"
    data_yaml = dataset_dir / "data.yaml"
    model_output_dir = base_dir / "models"

    print("项目根目录：", base_dir)
    print("data.yaml 路径：", data_yaml)

    if not data_yaml.exists():
        print("错误：找不到 data.yaml，请先运行 generate_math_dataset.py")
        return

    print("开始加载 YOLO 检测模型...")

    model = YOLO("yolov8n.pt")

    print("开始训练计算题验证码检测模型...")

    model.train(
        data=str(data_yaml),
        epochs=40,
        imgsz=320,
        batch=32,
        device=0,
        workers=0,
        project=str(model_output_dir),
        name="math_detect",
        exist_ok=True
    )

    best_model_path = model_output_dir / "math_detect" / "weights" / "best.pt"

    print("训练完成！")
    print("模型位置：", best_model_path)

    if best_model_path.exists():
        print("best.pt 已成功生成！")
    else:
        print("警告：没有找到 best.pt，请检查训练过程。")


if __name__ == "__main__":
    main()