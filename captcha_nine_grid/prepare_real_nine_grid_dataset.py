from pathlib import Path
import random
import json
import shutil
from PIL import Image, ImageDraw
from torchvision.datasets import CIFAR10


# 选择几个真实图片类别
SELECTED_CLASSES = [
    "cat",
    "dog",
    "automobile",
    "truck",
    "bird",
    "horse"
]

# CIFAR-10 的类别顺序
CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


def make_cell_image(img):
    """
    把 CIFAR-10 小图处理成 100x100 的 cell 图片。
    这样训练图片和九宫格切出来的小格风格更接近。
    """
    canvas = Image.new("RGB", (100, 100), "white")

    img = img.convert("RGB")
    img = img.resize((92, 92))

    canvas.paste(img, (4, 4))

    return canvas


def clear_dir(path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_classification_dataset(base_dir):
    """
    生成 YOLO 分类数据集：
    datasets/nine_grid_real_cls/train/类别名/图片
    datasets/nine_grid_real_cls/val/类别名/图片
    """
    dataset_dir = base_dir / "datasets" / "nine_grid_real_cls"

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"

    clear_dir(train_dir)
    clear_dir(val_dir)

    for split_dir in [train_dir, val_dir]:
        for cls in SELECTED_CLASSES:
            (split_dir / cls).mkdir(parents=True, exist_ok=True)

    raw_dir = base_dir / "raw_datasets"

    print("开始下载/读取 CIFAR-10 数据集...")

    train_set = CIFAR10(
        root=str(raw_dir),
        train=True,
        download=True
    )

    val_set = CIFAR10(
        root=str(raw_dir),
        train=False,
        download=True
    )

    train_per_class = 2000
    val_per_class = 500

    def export_split(dataset, split_dir, per_class):
        counts = {cls: 0 for cls in SELECTED_CLASSES}

        for img, label_id in dataset:
            class_name = CIFAR10_CLASSES[label_id]

            if class_name not in SELECTED_CLASSES:
                continue

            if counts[class_name] >= per_class:
                continue

            cell_img = make_cell_image(img)

            save_path = split_dir / class_name / f"{class_name}_{counts[class_name]:04d}.jpg"
            cell_img.save(save_path)

            counts[class_name] += 1

            if all(counts[cls] >= per_class for cls in SELECTED_CLASSES):
                break

        print(f"{split_dir.name} 数据生成完成：", counts)

    export_split(train_set, train_dir, train_per_class)
    export_split(val_set, val_dir, val_per_class)

    print("真实图片 YOLO 分类数据集生成完成：", dataset_dir)


def get_image_pool(base_dir):
    """
    从 val 数据集中收集图片路径，用来拼九宫格测试图。
    """
    val_dir = base_dir / "datasets" / "nine_grid_real_cls" / "val"

    image_pool = {}

    for cls in SELECTED_CLASSES:
        cls_dir = val_dir / cls
        image_pool[cls] = list(cls_dir.glob("*.jpg"))

    return image_pool


def make_grid_image(cell_infos, save_path):
    """
    根据 9 个 cell 信息拼成一张九宫格图。
    """
    grid = Image.new("RGB", (300, 300), "white")
    draw = ImageDraw.Draw(grid)

    for idx, info in enumerate(cell_infos):
        row = idx // 3
        col = idx % 3

        x = col * 100
        y = row * 100

        img = Image.open(info["image_path"]).convert("RGB")
        grid.paste(img, (x, y))

        # 画边框
        draw.rectangle([x, y, x + 99, y + 99], outline="black", width=2)

    grid.save(save_path)


def generate_test_grids(base_dir):
    """
    生成真实图片九宫格测试图和答案标签。
    每张图中随机选择一个目标类别出现 3 次。
    """
    output_dir = base_dir / "test_images_real"
    clear_dir(output_dir)

    image_pool = get_image_pool(base_dir)

    labels = []

    test_num = 100

    random.seed(42)

    for i in range(1, test_num + 1):
        target_class = random.choice(SELECTED_CLASSES)

        target_positions = sorted(random.sample(range(1, 10), 3))

        other_classes = [c for c in SELECTED_CLASSES if c != target_class]

        # 保证非目标类别不会出现 3 次，避免干扰最终答案
        other_pool = other_classes * 2
        random.shuffle(other_pool)

        cell_infos = []
        other_index = 0

        for cell_id in range(1, 10):
            if cell_id in target_positions:
                cls = target_class
            else:
                cls = other_pool[other_index]
                other_index += 1

            img_path = random.choice(image_pool[cls])

            cell_infos.append({
                "cell_id": cell_id,
                "class": cls,
                "image_path": str(img_path)
            })

        image_name = f"nine_grid_real_{i:03d}.jpg"
        save_path = output_dir / image_name

        make_grid_image(cell_infos, save_path)

        labels.append({
            "image": image_name,
            "target_class": target_class,
            "answer": target_positions,
            "cell_classes": [
                {
                    "cell_id": info["cell_id"],
                    "class": info["class"]
                }
                for info in cell_infos
            ]
        })

    labels_path = output_dir / "labels.json"

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    print("真实图片九宫格测试图生成完成：", output_dir)
    print("答案标签：", labels_path)


def main():
    base_dir = Path(__file__).resolve().parent

    save_classification_dataset(base_dir)
    generate_test_grids(base_dir)

    print("全部完成！")
    print("下一步可以训练 YOLO 真实图片分类模型。")


if __name__ == "__main__":
    main()