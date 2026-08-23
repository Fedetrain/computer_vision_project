"""Run the fine-tuned YOLO model on an image, a video or a folder.

Usage:
    python predict_video.py --weights runs_smartcam/train/weights/best.pt --source videos/clip.mp4
    python predict_video.py --weights best.pt --source frames/ --conf 0.3 --no-show
"""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO inference on a video, image or folder")
    parser.add_argument("--weights", default="runs_smartcam/train/weights/best.pt", help="Path to the .pt weights")
    parser.add_argument("--source", required=True, help="Video file, image file, folder or camera index")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold (lower it to trade precision for recall)")
    parser.add_argument("--project", default="inferences", help="Output root folder")
    parser.add_argument("--name", default="predict", help="Run name inside the output folder")
    parser.add_argument("--no-save", action="store_true", help="Do not write the annotated output")
    parser.add_argument("--no-show", action="store_true", help="Do not open a preview window")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)

    model.predict(
        source=args.source,
        conf=args.conf,
        save=not args.no_save,
        show=not args.no_show,
        project=args.project,
        name=args.name,
    )

    print("\nInference completed.")
    if not args.no_save:
        print(f"Annotated output written under '{args.project}/{args.name}/'")


if __name__ == "__main__":
    main()
