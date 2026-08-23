"""Re-encode recorded clips to H.264 so they can be uploaded to Roboflow / played in a browser.

Usage:
    python convert_videos.py --input-dir videos
    python convert_videos.py --input-dir videos --pattern "recording*.mp4" --output-dir videos/h264
"""

import argparse
import glob
import os


import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Convert videos to H.264 (avc1)")
    parser.add_argument("--input-dir", default="videos", help="Folder containing the source videos")
    parser.add_argument("--pattern", default="*.mp4", help="Glob pattern applied inside the input folder")
    parser.add_argument("--output-dir", default=None, help="Output folder (default: alongside the source)")
    parser.add_argument("--suffix", default="_h264", help="Suffix appended to converted files")
    return parser.parse_args()


def convert(path, out_path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Cannot open {path}, skipping.")
        return 0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    # avc1 = H.264, the codec browsers and Roboflow accept.
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))

    frame_count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frame_count += 1

    cap.release()
    writer.release()
    return frame_count


def main():
    args = parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not files:
        raise SystemExit(f"No video matching '{args.pattern}' in {args.input_dir}")

    output_dir = args.output_dir or args.input_dir
    os.makedirs(output_dir, exist_ok=True)

    print("Converting videos to H.264...")
    for path in files:
        # Skip files already produced by a previous run.
        if args.suffix in os.path.basename(path):
            continue

        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(output_dir, f"{name}{args.suffix}.mp4")

        print(f"\nConverting {os.path.basename(path)}")
        frames = convert(path, out_path)
        print(f"Done: {os.path.basename(out_path)} ({frames} frames)")

    print("\nAll conversions finished.")


if __name__ == "__main__":
    main()
