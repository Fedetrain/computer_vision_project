"""Fine-tune YOLO on the merged 7-class kitchen dataset.

The dataset is multi-label (an image usually contains a range, one or more pans
and several burners), so `sklearn`'s `stratify` cannot be used directly. The
split below approximates stratification by assigning each image the *rarest*
class it contains and splitting inside those groups: the rare classes (person,
knife) end up represented in both train and validation instead of collapsing
into one of the two.

Usage:
    python train_yolo_merged.py --data datasets/merged/data.yaml --epochs 50
"""

import argparse
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Ultralytics not found. Install it with: pip install ultralytics") from exc


def perform_stratified_split(data_dir: Path, split_ratio: float = 0.7, seed: int = 42) -> None:
    """Move `1 - split_ratio` of the training images into val/, grouped by rarest class."""
    random.seed(seed)

    train_img_dir = data_dir / "train" / "images"
    train_lbl_dir = data_dir / "train" / "labels"
    val_img_dir = data_dir / "val" / "images"
    val_lbl_dir = data_dir / "val" / "labels"

    # A non-empty val/images means the split already happened: never split twice.
    if val_img_dir.exists() and len(os.listdir(val_img_dir)) > 0:
        print("Validation split already present, skipping.")
        return

    print(f"\nBuilding stratified split ({int(split_ratio * 100)}/{int((1 - split_ratio) * 100)})...")
    val_img_dir.mkdir(parents=True, exist_ok=True)
    val_lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Global frequency of every class, and the class set of every image.
    global_counts = defaultdict(int)
    image_labels = {}

    for file in (f for f in os.listdir(train_lbl_dir) if f.endswith(".txt")):
        classes_in_file = set()
        with open(train_lbl_dir / file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    class_id = int(parts[0])
                    classes_in_file.add(class_id)
                    global_counts[class_id] += 1
        image_labels[os.path.splitext(file)[0]] = classes_in_file

    # 2. Every image gets a single "target class": the rarest one it contains.
    stratify_groups = defaultdict(list)
    for img_base, classes in image_labels.items():
        if not classes:
            stratify_groups[-1].append(img_base)  # background / unlabelled images
            continue
        stratify_groups[min(classes, key=lambda c: global_counts[c])].append(img_base)

    # 3. Split inside every group so each class keeps its train/val proportion.
    val_images = []
    for img_list in stratify_groups.values():
        random.shuffle(img_list)
        val_images.extend(img_list[int(len(img_list) * split_ratio):])

    # 4. Move the selected images and their labels.
    moved = 0
    for img_base in val_images:
        lbl_src = train_lbl_dir / f"{img_base}.txt"
        for ext in (".jpg", ".jpeg", ".png"):
            img_src = train_img_dir / f"{img_base}{ext}"
            if img_src.exists():
                shutil.move(str(img_src), str(val_img_dir / f"{img_base}{ext}"))
                if lbl_src.exists():
                    shutil.move(str(lbl_src), str(val_lbl_dir / f"{img_base}.txt"))
                moved += 1
                break

    print(f"Split completed: {moved} files moved to validation.")


def print_metrics(metrics) -> None:
    print("\n" + "=" * 56)
    print("FINAL TRAINING METRICS")
    print("=" * 56)

    results = metrics.results_dict
    precision = results.get("metrics/precision(B)", 0)
    recall = results.get("metrics/recall(B)", 0)

    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

    print(f"mAP@50-95 : {results.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"mAP@50    : {results.get('metrics/mAP50(B)', 0):.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

    if getattr(metrics, "box", None) is not None:
        print("-" * 56)
        print(f"{'Class':<16} {'mAP@50-95':>12}")
        print("-" * 56)
        for idx, name in metrics.names.items():
            if idx < len(metrics.box.maps):
                print(f"{name:<16} {metrics.box.maps[idx]:>12.4f}")

    print("=" * 56)
    print("Loss curves, PR curve and confusion matrix are saved in the run folder.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on the merged kitchen dataset")
    parser.add_argument("--data", default="datasets/merged/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", default="yolo26n.pt", help="Pretrained checkpoint to fine-tune")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu' or a CUDA index like '0'")
    parser.add_argument("--project", default="runs_smartcam")
    parser.add_argument("--run-name", default="train_no_aug")
    parser.add_argument("--split-ratio", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def main() -> None:
    args = parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found: {data_yaml}")

    perform_stratified_split(data_yaml.parent, split_ratio=args.split_ratio, seed=args.seed)

    device = resolve_device(args.device)
    print(f"\n=== Training on {data_yaml} (device: {device}) ===")

    model = YOLO(args.model)

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=args.project,
        name=args.run_name,
        seed=args.seed,
        pretrained=True,
        # Early stopping and overfitting prevention: the dataset is small, so the
        # model memorises it quickly without these.
        patience=10,
        dropout=0.15,
        weight_decay=0.001,
        label_smoothing=0.1,
    )

    print("\nTraining completed. Running the final validation pass...")
    print_metrics(model.val())


if __name__ == "__main__":
    main()
