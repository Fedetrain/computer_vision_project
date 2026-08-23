"""Fine-tune YOLO26n on the self-collected, self-annotated kitchen dataset.

Differences from `train_yolo_merged.py`:
  * the split is non-destructive - files are *copied* into `splits/`, so the
    original Roboflow export is never modified and the run is repeatable;
  * a train/valid/test split is generated (not just train/val) and a matching
    `data_train_autogen.yaml` is written, which also repairs the broken relative
    paths Roboflow exports sometimes contain (`../train/images`);
  * the device string is validated so a CUDA request silently falls back to CPU;
  * validation and test metrics are printed per class at the end.

Usage:
    python train_yolo_custom.py --data datasets/custom/data.yaml --epochs 80
"""

import argparse
import csv
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyYAML not found. Install it with: pip install pyyaml") from exc

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Ultralytics not found. Install it with: pip install ultralytics") from exc


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def format_seconds(total_seconds: float) -> str:
    sec = int(round(total_seconds))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def count_completed_epochs(results_csv: Path) -> int:
    if not results_csv.exists():
        return 0
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    # Header + one row per completed epoch.
    return max(0, len(rows) - 1)


def metric_value(results_dict: dict, key: str) -> float:
    try:
        return float(results_dict.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def print_metrics_block(title: str, metrics) -> None:
    results = getattr(metrics, "results_dict", {}) or {}
    precision = metric_value(results, "metrics/precision(B)")
    recall = metric_value(results, "metrics/recall(B)")
    map50 = metric_value(results, "metrics/mAP50(B)")
    map50_95 = metric_value(results, "metrics/mAP50-95(B)")
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    print("\n" + "=" * 64)
    print(f"{title} METRICS")
    print("=" * 64)
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1-score   : {f1:.4f}")
    print(f"mAP@50     : {map50:.4f}")
    print(f"mAP@50-95  : {map50_95:.4f}")

    names = getattr(metrics, "names", None)
    maps = getattr(getattr(metrics, "box", None), "maps", []) or []
    if names and len(maps):
        print("-" * 64)
        print(f"{'Class':<24} {'mAP@50-95':>12}")
        print("-" * 64)
        for idx, name in names.items():
            if idx < len(maps):
                print(f"{name:<24} {float(maps[idx]):>12.4f}")
    print("=" * 64)


def cleanup_best_only(save_dir: Path) -> None:
    """Delete every checkpoint but best.pt (last.pt and epoch snapshots are large)."""
    weights_dir = save_dir / "weights"
    best_pt = weights_dir / "best.pt"
    if not weights_dir.exists() or not best_pt.exists():
        return

    for pt_file in weights_dir.glob("*.pt"):
        if pt_file.name != "best.pt":
            pt_file.unlink(missing_ok=True)


def resolve_device(requested_device: str) -> str:
    """Return a safe Ultralytics device string for the local hardware."""
    req = str(requested_device).strip().lower()
    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0

    if req == "auto":
        return "0" if has_cuda else "cpu"
    if req == "cpu":
        return "cpu"

    if not has_cuda:
        print("[WARN] CUDA unavailable, falling back to device='cpu'.")
        return "cpu"

    return requested_device


def resolve_train_dirs(data_yaml: Path, cfg: dict) -> tuple:
    """Resolve the train image/label folders even when data.yaml has broken relative paths."""
    dataset_root = data_yaml.parent

    train_img_dir = (dataset_root / Path(str(cfg.get("train", "train/images")))).resolve()

    # Roboflow exports often contain '../train/images', which breaks when the
    # yaml sits inside the dataset root.
    if not train_img_dir.exists():
        train_img_dir = (dataset_root / "train" / "images").resolve()

    train_lbl_dir = train_img_dir.parent / "labels"
    if not train_lbl_dir.exists():
        train_lbl_dir = (dataset_root / "train" / "labels").resolve()

    return train_img_dir, train_lbl_dir


def build_split(
    train_img_dir: Path,
    train_lbl_dir: Path,
    out_root: Path,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    rebuild: bool,
) -> tuple:
    """Create a non-destructive train/valid/test split by copying files."""
    split_root = out_root / "splits"
    split_train_img = split_root / "train" / "images"
    split_train_lbl = split_root / "train" / "labels"
    split_val_img = split_root / "valid" / "images"
    split_val_lbl = split_root / "valid" / "labels"
    split_test_img = split_root / "test" / "images"
    split_test_lbl = split_root / "test" / "labels"

    if rebuild and split_root.exists():
        shutil.rmtree(split_root)

    for d in (split_train_img, split_train_lbl, split_val_img, split_val_lbl, split_test_img, split_test_lbl):
        d.mkdir(parents=True, exist_ok=True)

    # Reuse an existing split unless a rebuild was requested.
    if not rebuild and any(split_train_img.iterdir()) and any(split_val_img.iterdir()):
        return split_train_img, split_val_img, split_test_img

    images = [p for p in train_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not images:
        raise FileNotFoundError(f"No image found in: {train_img_dir}")

    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    n_train = n - n_val - n_test

    groups = (
        (images[:n_train], split_train_img, split_train_lbl),
        (images[n_train:n_train + n_val], split_val_img, split_val_lbl),
        (images[n_train + n_val:], split_test_img, split_test_lbl),
    )

    counts = []
    for group, dst_img, dst_lbl in groups:
        for img in group:
            shutil.copy2(img, dst_img / img.name)
            lbl = train_lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, dst_lbl / lbl.name)
        counts.append(len(group))

    print(f"Split created -> train: {counts[0]}, valid: {counts[1]}, test: {counts[2]}")
    return split_train_img, split_val_img, split_test_img


def write_autogen_yaml(src_yaml: Path, out_root: Path, train_img: Path, val_img: Path, test_img: Path) -> Path:
    with src_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    names = cfg.get("names")
    nc = cfg.get("nc")
    if nc is None and isinstance(names, list):
        nc = len(names)

    if nc is None or names is None:
        raise ValueError("data.yaml does not contain valid 'nc' and 'names' fields.")

    autogen = {
        "train": train_img.as_posix(),
        "val": val_img.as_posix(),
        "test": test_img.as_posix(),
        "nc": int(nc),
        "names": names,
    }

    out_yaml = out_root / "data_train_autogen.yaml"
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(autogen, f, sort_keys=False, allow_unicode=False)

    return out_yaml


def pick_model_path(user_model: str) -> str:
    if Path(user_model).exists():
        return user_model

    for fallback in (Path("models") / "yolo26n.pt", Path("yolo26n.pt")):
        if fallback.exists():
            return str(fallback)

    raise FileNotFoundError(
        "YOLO26n checkpoint not found. Pass --model with the right path (e.g. models/yolo26n.pt)."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26n on the custom kitchen dataset")
    parser.add_argument("--data", default="datasets/custom/data.yaml")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--project", default="runs_smartcam")
    parser.add_argument("--name", default="yolo26n_custom")
    parser.add_argument("--rebuild-split", action="store_true")
    parser.add_argument(
        "--best-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep only weights/best.pt when training ends",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_yaml = Path(args.data).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    if args.val_ratio + args.test_ratio >= 0.9:
        raise ValueError("val-ratio + test-ratio is too high; use smaller values.")

    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    train_img_dir, train_lbl_dir = resolve_train_dirs(data_yaml, cfg)
    if not train_img_dir.exists() or not train_lbl_dir.exists():
        raise FileNotFoundError(f"Invalid train folders. images={train_img_dir} labels={train_lbl_dir}")

    dataset_root = data_yaml.parent
    split_train_img, split_val_img, split_test_img = build_split(
        train_img_dir=train_img_dir,
        train_lbl_dir=train_lbl_dir,
        out_root=dataset_root,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        rebuild=args.rebuild_split,
    )

    train_yaml = write_autogen_yaml(
        src_yaml=data_yaml,
        out_root=dataset_root,
        train_img=split_train_img,
        val_img=split_val_img,
        test_img=split_test_img,
    )

    model_path = pick_model_path(args.model)
    device = resolve_device(args.device)
    print(f"Model:      {model_path}")
    print(f"Data yaml:  {train_yaml}")
    print(f"Device:     {device}")

    model = YOLO(model_path)
    start_dt = datetime.now()
    t0 = time.perf_counter()
    train_results = model.train(
        data=str(train_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        seed=args.seed,
        project=args.project,
        name=args.name,
        pretrained=True,
        patience=20,
        cos_lr=True,
        close_mosaic=10,
    )
    elapsed_sec = time.perf_counter() - t0
    end_dt = datetime.now()

    save_dir = Path(getattr(train_results, "save_dir", Path(args.project) / args.name))
    best_weights = save_dir / "weights" / "best.pt"

    completed_epochs = count_completed_epochs(save_dir / "results.csv")

    print("\n" + "=" * 64)
    print("TRAINING TIME")
    print("=" * 64)
    print(f"Start            : {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End              : {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration   : {format_seconds(elapsed_sec)} ({elapsed_sec:.1f} s)")
    print(f"Epochs completed : {completed_epochs}/{args.epochs}")
    if completed_epochs > 0:
        print(f"Avg time/epoch   : {elapsed_sec / completed_epochs:.1f} s")
    print("=" * 64)

    # Final evaluation always uses the best checkpoint, not the last one.
    eval_model = YOLO(str(best_weights if best_weights.exists() else model_path))
    print_metrics_block("VALIDATION", eval_model.val(data=str(train_yaml), split="val", imgsz=args.imgsz, device=device))
    print_metrics_block("TEST", eval_model.val(data=str(train_yaml), split="test", imgsz=args.imgsz, device=device))

    print("\nArtifacts:")
    print(f"- Run folder      : {save_dir}")
    print(f"- Best weights    : {best_weights}")
    print(f"- Training CSV    : {save_dir / 'results.csv'}")
    print(f"- Confusion matrix: {save_dir / 'confusion_matrix.png'}")
    print(f"- PR curve        : {save_dir / 'PR_curve.png'}")

    if args.best_only:
        cleanup_best_only(save_dir)
        print("best-only enabled: kept only weights/best.pt")

    print("Training completed.")


if __name__ == "__main__":
    main()
