from pathlib import Path
from ultralytics import YOLO


def main():
    base_dir = Path(__file__).resolve().parent

    data_dir = base_dir / "datasets" / "nine_grid_real_cls"
    model_output_dir = base_dir / "models"

    print("项目根目录：", base_dir)
    print("真实图片分类数据集：", data_dir)
    print("模型输出目录：", model_output_dir)

    if not data_dir.exists():
        print("错误：找不到真实图片分类数据集。")
        print("请先运行 prepare_real_nine_grid_dataset.py")
        return

    print("开始加载 YOLO 分类模型...")

    model = YOLO("yolov8n-cls.pt")

    print("开始训练真实图片九宫格分类模型...")

    model.train(
        data=str(data_dir),
        epochs=30,
        imgsz=160,
        batch=16,
        device="cpu",
        workers=0,
        project=str(model_output_dir),
        name="nine_grid_real_cls",
        exist_ok=True
    )

    best_model_path = model_output_dir / "nine_grid_real_cls" / "weights" / "best.pt"

    print("训练完成！")
    print("模型应该保存到：", best_model_path)

    if best_model_path.exists():
        print("best.pt 已成功生成！")
    else:
        print("警告：没有找到 best.pt，请检查训练过程是否报错。")


if __name__ == "__main__":
    main()