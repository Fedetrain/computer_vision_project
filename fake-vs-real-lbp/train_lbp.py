"""Real vs AI-generated face classification with Local Binary Patterns.

Classic feature-engineering counterpart to the CNN in `fake-vs-real-cnn/`.

Pipeline
--------
1. Real faces are detected with a Haar cascade, cropped and resized to 150x150
   (the AI-generated set is already cropped to that size).
2. Two LBP descriptors are computed per face and turned into normalised
   histograms: 8 points and 256 points, each with a `uniform` or `default`
   method depending on `--config`.
3. Subject-disjoint split 60/20/20: the split is performed over unique subject
   IDs (the folder name), never over individual images, so no subject can appear
   in both train and test. This is what keeps the reported accuracy honest.
4. Random Forest / Logistic Regression / LinearSVC are trained on both
   descriptors, with and without standardisation; the best model on validation
   is refit, evaluated on test and persisted together with its scaler.

Usage:
    python train_lbp.py --real-dir data/lfw --fake-dir data/fake --config normal
    python train_lbp.py --real-dir data/lfw --fake-dir data/fake --config inverted
"""

import argparse
import os
import pickle

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm import tqdm


RADIUS = 1
POINTS_P8 = 8
POINTS_P256 = 256

# `normal`   -> P8 uniform + P256 default (the configuration described in the report)
# `inverted` -> P8 default + P256 uniform (the better performing one, see README)
CONFIGS = {
    "normal": {"p8": "uniform", "p256": "default"},
    "inverted": {"p8": "default", "p256": "uniform"},
}

FACE_SIZE = (150, 150)


def init_cascade_classifier(cascade_path: str):
    face_cascade = cv2.CascadeClassifier()
    if not face_cascade.load(cv2.samples.findFile(cascade_path)):
        raise FileNotFoundError(f"Could not load the cascade classifier: {cascade_path}")
    return face_cascade


def crop_face(img, cascade):
    """Return the single detected face resized to 150x150, or None."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    # Ambiguous images (0 or >1 faces) are discarded rather than guessed.
    if len(faces) != 1:
        return None

    x, y, w, h = faces[0]
    return cv2.resize(img[y:y + h, x:x + w], FACE_SIZE)


def lbp_histogram(gray, points, method):
    """Normalised histogram of the LBP codes.

    `uniform` keeps only the patterns with at most two 0/1 transitions and bins
    everything else together, which yields P + 2 bins. `default` yields 2^P
    codes, so it is only tractable for P = 8 (256 bins).
    """
    lbp = local_binary_pattern(gray, points, RADIUS, method)

    if method == "uniform":
        hist, _ = np.histogram(
            lbp, bins=np.arange(0, points + 3), range=(0, points + 2), density=True
        )
    else:
        hist, _ = np.histogram(lbp, bins=256, range=(0, 256), density=True)

    return hist


def extract_features(folder, is_fake, cascade, methods):
    """Walk `folder` and return (hist_p8, hist_p256, labels, subject ids)."""
    feats_p8, feats_p256, labels, subjects = [], [], [], []

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")

    # os.walk yields one tuple per directory; with LFW-style layouts the folder
    # name is the subject identity, which is exactly what the split needs.
    desc = "fake" if is_fake else "real"
    for root, _, files in tqdm(os.walk(folder), desc=f"Processing {desc}"):
        for file in files:
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img = cv2.imread(os.path.join(root, file))
            if img is None:
                continue

            if not is_fake:
                img = crop_face(img, cascade)
                if img is None:
                    continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            feats_p8.append(lbp_histogram(gray, POINTS_P8, methods["p8"]))
            feats_p256.append(lbp_histogram(gray, POINTS_P256, methods["p256"]))
            labels.append(1 if is_fake else 0)
            subjects.append(os.path.basename(root))

    return feats_p8, feats_p256, labels, subjects


def split_by_subject(features, labels, subjects, seed=42):
    """60/20/20 split over *subjects*, so no identity leaks across the splits."""
    subjects = np.array(subjects)
    features = np.array(features)
    labels = np.array(labels)

    unique_subjects = np.unique(subjects)

    train_subjects, temp_subjects = train_test_split(unique_subjects, test_size=0.4, random_state=seed)
    val_subjects, test_subjects = train_test_split(temp_subjects, test_size=0.5, random_state=seed)

    # Boolean masks selecting every image belonging to the subjects of a split.
    mask_train = np.isin(subjects, train_subjects)
    mask_val = np.isin(subjects, val_subjects)
    mask_test = np.isin(subjects, test_subjects)

    return {
        "X_train": features[mask_train],
        "X_val": features[mask_val],
        "X_test": features[mask_test],
        "y_train": labels[mask_train],
        "y_val": labels[mask_val],
        "y_test": labels[mask_test],
    }


def build_model(name):
    return {
        "Random Forest": lambda: RandomForestClassifier(random_state=42),
        # max_iter is raised because the solver does not converge with the default 100.
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
        "Linear SVC": lambda: LinearSVC(),
    }[name]()


MODEL_NAMES = ["Random Forest", "Logistic Regression", "Linear SVC"]


def fit_and_score(model, standardize, data):
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    if standardize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

    model.fit(X_train, y_train)
    return model.score(X_train, y_train), model.score(X_val, y_val)


def evaluate_grid(datasets):
    """Train every (model, descriptor, standardisation) combination."""
    rows = []
    for descriptor, data in datasets.items():
        for name in MODEL_NAMES:
            for standardize in (True, False):
                acc_train, acc_val = fit_and_score(build_model(name), standardize, data)
                print(f"{name:<20} {descriptor:<5} std={str(standardize):<5} val={acc_val:.4f}")
                rows.append(
                    {
                        "Model": name,
                        "Descriptor": descriptor,
                        "Standardized": standardize,
                        "Accuracy Train": acc_train,
                        "Accuracy Val": acc_val,
                    }
                )
    return pd.DataFrame(rows)


def train_best_model(results: pd.DataFrame, datasets, output_dir, show_plots=True):
    best = results.loc[results["Accuracy Val"].idxmax()]
    data = datasets[best["Descriptor"]]

    model = build_model(best["Model"])

    X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]

    os.makedirs(output_dir, exist_ok=True)

    if best["Standardized"]:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        with open(os.path.join(output_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    model.fit(X_train, y_train)

    print(f"\nBest model: {best['Model']} on {best['Descriptor']} (standardized={best['Standardized']})")
    print(f"Validation accuracy: {model.score(X_val, y_val):.4f}")
    print(f"Test accuracy:       {model.score(X_test, y_test):.4f}")

    if show_plots:
        for split_name, X, y in (("Validation set", X_val, y_val), ("Test set", X_test, y_test)):
            disp = ConfusionMatrixDisplay.from_predictions(y, model.predict(X), cmap="Blues")
            disp.ax_.set_title(split_name)
            plt.show()

    model_path = os.path.join(output_dir, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")

    # The predictor needs to know which descriptor the saved model expects.
    with open(os.path.join(output_dir, "descriptor.txt"), "w", encoding="utf-8") as f:
        f.write(best["Descriptor"])

    return best


def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Train LBP-based real vs AI face classifiers")
    parser.add_argument("--real-dir", required=True, help="Root folder of real faces (e.g. LFW, one folder per subject)")
    parser.add_argument("--fake-dir", required=True, help="Root folder of AI-generated faces, already cropped to 150x150")
    parser.add_argument("--config", choices=sorted(CONFIGS), default="normal", help="LBP method assignment")
    parser.add_argument("--cascade", default=os.path.join(here, "haarcascade_frontalface_alt.xml"))
    parser.add_argument("--output-dir", default=None, help="Where to store features, model and scaler (default: artifacts/<config>)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true", help="Do not open matplotlib windows")
    parser.add_argument("--rebuild", action="store_true", help="Recompute the features even if the cache exists")
    return parser.parse_args()


def main():
    args = parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or os.path.join(here, "artifacts", args.config)
    os.makedirs(output_dir, exist_ok=True)

    methods = CONFIGS[args.config]
    print(f"LBP configuration '{args.config}': P8={methods['p8']}, P256={methods['p256']}")

    cache_p8 = os.path.join(output_dir, "dataset_p8.pkl")
    cache_p256 = os.path.join(output_dir, "dataset_p256.pkl")

    # Feature extraction over tens of thousands of faces takes a while, so the
    # split is cached and reused unless --rebuild is passed.
    if not args.rebuild and os.path.exists(cache_p8) and os.path.exists(cache_p256):
        print("Reusing cached features.")
        with open(cache_p8, "rb") as f:
            data_p8 = pickle.load(f)
        with open(cache_p256, "rb") as f:
            data_p256 = pickle.load(f)
    else:
        cascade = init_cascade_classifier(args.cascade)

        real_p8, real_p256, real_labels, real_subjects = extract_features(
            args.real_dir, is_fake=False, cascade=cascade, methods=methods
        )
        fake_p8, fake_p256, fake_labels, fake_subjects = extract_features(
            args.fake_dir, is_fake=True, cascade=None, methods=methods
        )

        data_p8 = split_by_subject(
            real_p8 + fake_p8, real_labels + fake_labels, real_subjects + fake_subjects, seed=args.seed
        )
        data_p256 = split_by_subject(
            real_p256 + fake_p256, real_labels + fake_labels, real_subjects + fake_subjects, seed=args.seed
        )

        with open(cache_p8, "wb") as f:
            pickle.dump(data_p8, f)
        with open(cache_p256, "wb") as f:
            pickle.dump(data_p256, f)
        print(f"Features cached in {output_dir}")

    datasets = {"p8": data_p8, "p256": data_p256}

    results = evaluate_grid(datasets)
    train_best_model(results, datasets, output_dir, show_plots=not args.no_plots)

    print("\n" + results.to_string(index=False))


if __name__ == "__main__":
    main()
