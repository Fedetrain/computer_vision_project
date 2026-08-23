"""Classify a single image with a model trained by `train_lbp.py`.

The script reproduces the training-time preprocessing exactly: detect the face,
crop it to 150x150, convert to grayscale, compute the LBP histogram for the
descriptor the model was trained on, apply the saved scaler if there is one.

Usage:
    python predict.py --image face.jpg --artifacts artifacts/normal
    python predict.py --image cropped_fake.png --artifacts artifacts/normal --no-resize
"""

import argparse
import os
import pickle

import cv2

from train_lbp import (
    CONFIGS,
    FACE_SIZE,
    POINTS_P8,
    POINTS_P256,
    init_cascade_classifier,
    lbp_histogram,
)


def detect_and_crop(img, cascade, resize=True):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) != 1:
        print(f"Expected exactly one face, found {len(faces)}.")
        return None

    x, y, w, h = faces[0]
    face = img[y:y + h, x:x + w]

    return cv2.resize(face, FACE_SIZE) if resize else face


def load_artifacts(artifacts_dir):
    with open(os.path.join(artifacts_dir, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)

    scaler = None
    scaler_path = os.path.join(artifacts_dir, "scaler.pkl")
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

    descriptor_path = os.path.join(artifacts_dir, "descriptor.txt")
    descriptor = "p8"
    if os.path.exists(descriptor_path):
        with open(descriptor_path, encoding="utf-8") as f:
            descriptor = f.read().strip()

    return model, scaler, descriptor


def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Classify a face as real or AI-generated using LBP features")
    parser.add_argument("--image", required=True, help="Image to classify")
    parser.add_argument("--artifacts", default=os.path.join(here, "artifacts", "normal"),
                        help="Folder produced by train_lbp.py")
    parser.add_argument("--config", choices=sorted(CONFIGS), default="normal", help="LBP method assignment used at training time")
    parser.add_argument("--cascade", default=os.path.join(here, "haarcascade_frontalface_alt.xml"))
    parser.add_argument(
        "--no-resize",
        action="store_true",
        help="Skip the 150x150 resize: images from the fake dataset are already at that size",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not load the image at {args.image}")

    cascade = init_cascade_classifier(args.cascade)
    face = detect_and_crop(img, cascade, resize=not args.no_resize)
    if face is None:
        raise SystemExit("No usable face found in the image.")

    model, scaler, descriptor = load_artifacts(args.artifacts)

    methods = CONFIGS[args.config]
    points = POINTS_P8 if descriptor == "p8" else POINTS_P256
    hist = lbp_histogram(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), points, methods[descriptor])

    # The estimator expects a 2D array of shape (n_samples, n_features).
    features = hist.reshape(1, -1)
    if scaler is not None:
        features = scaler.transform(features)

    prediction = model.predict(features)[0]

    print(f"Descriptor:      {descriptor} ({methods[descriptor]})")
    print(f"Resize applied:  {'no' if args.no_resize else 'yes'}")
    print(f"Predicted class: {'AI-generated' if prediction == 1 else 'Real'}")


if __name__ == "__main__":
    main()
