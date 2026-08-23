"""Sample frames from videos to build an annotation set.

This is the first step of the custom dataset: the recorded clips are sampled at
a fixed rate (2 frames per second by default) and the resulting JPEGs are then
uploaded to Roboflow and labelled by hand.

Usage:
    python extract_frames.py --input-dir videos --output-dir frames
    python extract_frames.py --input-dir videos --fps-out 1
"""

import argparse
import glob
import os

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames from videos for annotation")
    parser.add_argument("--input-dir", default="videos", help="Folder containing the source videos")
    parser.add_argument("--pattern", default="*.mp4", help="Glob pattern applied inside the input folder")
    parser.add_argument("--output-dir", default="frames", help="Where the extracted JPEGs are written")
    parser.add_argument("--fps-out", type=float, default=2.0, help="Frames to keep per second of video")
    return parser.parse_args()


def main():
    args = parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not files:
        raise SystemExit(f"No video matching '{args.pattern}' in {args.input_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    print("Extracting frames...")

    total_saved = 0
    for path in files:
        # Skip the H.264 copies produced by convert_videos.py.
        if "_h264" in os.path.basename(path):
            continue

        print(f"\nReading {os.path.basename(path)}")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print("Cannot open the file, skipping.")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        # Keeping every frame would give near-duplicate images.
        step = max(1, int(round(fps / args.fps_out)))
        stem = os.path.splitext(os.path.basename(path))[0]

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                out_path = os.path.join(args.output_dir, f"{stem}_frame_{total_saved:04d}.jpg")
                cv2.imwrite(out_path, frame)
                total_saved += 1

            frame_idx += 1

        cap.release()

    print(f"\nDone: {total_saved} frames written to {args.output_dir}")


if __name__ == "__main__":
    main()
