"""Baseline comparison: EPIC-KITCHENS Faster R-CNN on a video.

The public EPIC-KITCHENS detector ships as a TensorFlow 1 frozen graph. Instead
of downgrading TensorFlow, the graph is imported into TF2 through
`tf.compat.v1.wrap_function` and pruned to the four detection tensors, which
makes it callable like any eager function.

Usage:
    python predict_video_fasterrcnn.py \
        --model models/EPICKitchens-FasterRCNN-checkpoint/frozen_inference_graph.pb \
        --labels models/EPICKitchens_FasterRCNN_label_map.pbtxt \
        --video videos/clip.mp4 --output inferences/clip_fasterrcnn.mp4
"""

import argparse
import os
import re
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the EPIC-KITCHENS Faster R-CNN on a video and save the annotated output."
    )
    parser.add_argument(
        "--model",
        default="models/EPICKitchens-FasterRCNN-checkpoint/frozen_inference_graph.pb",
        help="Path to frozen_inference_graph.pb",
    )
    parser.add_argument(
        "--labels",
        default="models/EPICKitchens_FasterRCNN_label_map.pbtxt",
        help="Path to the .pbtxt label map",
    )
    parser.add_argument("--video", default="videos/clip.mp4", help="Input video path")
    parser.add_argument("--output", default="inferences/clip_fasterrcnn.mp4", help="Output video path")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="If > 0, process only the first N frames (useful for quick tests)",
    )
    return parser.parse_args()


def load_label_map(pbtxt_path: str) -> dict:
    with open(pbtxt_path, "r", encoding="utf-8") as f:
        txt = f.read()

    pattern = re.compile(r"item\s*\{\s*id:\s*(\d+)\s*name:\s*'([^']+)'\s*\}", re.MULTILINE)
    return {int(class_id): class_name for class_id, class_name in pattern.findall(txt)}


def load_frozen_model(pb_path: str):
    """Load a TF1 frozen graph into TF2 and expose it as a callable."""
    graph_def = tf.compat.v1.GraphDef()
    with tf.io.gfile.GFile(pb_path, "rb") as f:
        graph_def.ParseFromString(f.read())

    wrapped = tf.compat.v1.wrap_function(lambda: tf.import_graph_def(graph_def, name=""), [])
    graph = wrapped.graph

    input_tensor = graph.get_tensor_by_name("image_tensor:0")
    boxes = graph.get_tensor_by_name("detection_boxes:0")
    scores = graph.get_tensor_by_name("detection_scores:0")
    classes = graph.get_tensor_by_name("detection_classes:0")
    num = graph.get_tensor_by_name("num_detections:0")

    return wrapped.prune(feeds=[input_tensor], fetches=[boxes, scores, classes, num])


def draw_boxes(
    frame_bgr: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    labels: dict,
    conf_threshold: float,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]

    for i in range(min(len(scores), len(boxes), len(classes))):
        score = float(scores[i])
        if score < conf_threshold:
            continue

        cls_id = int(classes[i])
        # The graph returns normalised (y_min, x_min, y_max, x_max) coordinates.
        y_min, x_min, y_max, x_max = boxes[i]

        x1 = max(0, min(w - 1, int(x_min * w)))
        y1 = max(0, min(h - 1, int(y_min * h)))
        x2 = max(0, min(w - 1, int(x_max * w)))
        y2 = max(0, min(h - 1, int(y_max * h)))

        text = f"{labels.get(cls_id, f'class_{cls_id}')} {score:.2f}"

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 200, 255), 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame_bgr, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 200, 255), -1)
        cv2.putText(
            frame_bgr,
            text,
            (x1 + 3, max(10, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )

    return frame_bgr


def main() -> None:
    args = parse_args()

    for label, path in (("Model", args.model), ("Label map", args.labels), ("Video", args.video)):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} not found: {path}")

    labels = load_label_map(args.labels)
    infer = load_frozen_model(args.model)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open output writer: {args.output}")

    frame_idx = 0
    print("Starting inference...")

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        frame_idx += 1
        if args.max_frames > 0 and frame_idx > args.max_frames:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        input_batch = np.expand_dims(frame_rgb, axis=0).astype(np.uint8)

        boxes_t, scores_t, classes_t, _ = infer(tf.constant(input_batch))

        annotated = draw_boxes(
            frame_bgr,
            boxes_t.numpy()[0],
            scores_t.numpy()[0],
            classes_t.numpy()[0],
            labels,
            args.conf,
        )
        writer.write(annotated)

        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx} frames...")

    cap.release()
    writer.release()

    print("Inference completed.")
    print(f"Output saved to: {out_path}")


if __name__ == "__main__":
    main()
