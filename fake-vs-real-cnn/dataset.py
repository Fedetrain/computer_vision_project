"""Dataset assembly for the real-vs-AI face classifier.

Images are pulled from four folders (two AI-generated sources, two real ones),
resized to 224x224, scaled to [0, 1] and split 70/15/15 with stratification so
that the real/fake ratio is identical in train, validation and test.

Label convention: 0 = AI-generated, 1 = real.

Because loading ~24k images takes minutes, the resulting split is cached to a
pickle file and reused by `train_cnn.py`.
"""

import argparse
import os
import pickle

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def _load_image(img_path, img_size):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, img_size)
    return img.astype("float32") / 255.0


def _collect(folder, label, limit, img_size, images, labels):
    """Walk `folder` and append at most `limit` images with the given label."""
    if not folder or not os.path.isdir(folder):
        print(f"[WARN] folder not found, skipped: {folder}")
        return 0

    count = 0
    for root, _, files in tqdm(os.walk(folder), desc=os.path.basename(folder)):
        for file in files:
            if count >= limit:
                return count
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = _load_image(os.path.join(root, file), img_size)
            if img is not None:
                images.append(img)
                labels.append(label)
                count += 1
    return count


def build_dataset(
    fake_dirs,
    real_dirs,
    fake_limits,
    real_limits,
    img_size=(224, 224),
    seed=42,
):
    images, labels = [], []

    for folder, limit in zip(fake_dirs, fake_limits):
        n = _collect(folder, 0, limit, img_size, images, labels)
        print(f"AI-generated from {folder}: {n}")

    for folder, limit in zip(real_dirs, real_limits):
        n = _collect(folder, 1, limit, img_size, images, labels)
        print(f"Real from {folder}: {n}")

    if not images:
        raise RuntimeError("No image loaded: check the input folders.")

    images = np.array(images)
    labels = np.array(labels)

    # stratify keeps the class ratio constant across all three splits.
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.3, stratify=labels, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def save_cache(data, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"Dataset cached to {path}")


def load_cache(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Build and cache the real-vs-AI face dataset")
    parser.add_argument("--fake-dir", action="append", default=None, help="Folder of AI-generated faces (repeatable)")
    parser.add_argument("--real-dir", action="append", default=None, help="Folder of real faces (repeatable)")
    parser.add_argument("--fake-limit", action="append", type=int, default=None, help="Max images per fake folder")
    parser.add_argument("--real-limit", action="append", type=int, default=None, help="Max images per real folder")
    parser.add_argument("--img-size", type=int, default=224, help="Square image side")
    parser.add_argument("--cache", default="data/dataset_224.pkl", help="Output pickle path")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _pad(limits, folders, default):
    limits = limits or []
    return [limits[i] if i < len(limits) else default for i in range(len(folders))]


def main():
    args = parse_args()

    fake_dirs = args.fake_dir or []
    real_dirs = args.real_dir or []
    if not fake_dirs or not real_dirs:
        raise SystemExit("Provide at least one --fake-dir and one --real-dir (see README).")

    data = build_dataset(
        fake_dirs=fake_dirs,
        real_dirs=real_dirs,
        fake_limits=_pad(args.fake_limit, fake_dirs, 6000),
        real_limits=_pad(args.real_limit, real_dirs, 6000),
        img_size=(args.img_size, args.img_size),
        seed=args.seed,
    )
    save_cache(data, args.cache)


if __name__ == "__main__":
    main()
