# Smart Cam — Kitchen Object Detection

Object detection on a cooktop scene, trained on a dataset collected and annotated from
scratch, and benchmarked against a pre-trained academic detector.

**Results (validation, 616 images / 1051 instances):** `mAP@50 = 0.933`,
`mAP@50-95 = 0.630`, precision `0.948`, recall `0.852`. Early-stopped at epoch 47/50.

## Classes

`pan`, `pot`, `range`, `burner_on`, `person`, `knife`, `burner_off`

The class set is deliberately **state-aware**: `burner_on` / `burner_off` describe the
operating state of the cooktop, not just object presence, which is what a safety
application would actually consume. An earlier `flame` class was merged into
`burner_on` for the same reason.

Per-class `mAP@50` at the best epoch:

| Class | Images | Instances | P | R | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pan | 143 | 192 | 0.972 | 0.797 | 0.946 | 0.741 |
| pot | 86 | 119 | 0.938 | 0.975 | 0.989 | 0.834 |
| range | 382 | 393 | 0.955 | 0.858 | 0.947 | 0.613 |
| burner_on | 50 | 92 | 0.984 | 0.978 | 0.994 | 0.740 |
| person | 9 | 9 | 0.849 | 0.667 | 0.793 | 0.277 |
| knife | 31 | 51 | 0.974 | 0.722 | 0.874 | 0.443 |
| burner_off | 65 | 195 | 0.964 | 0.969 | 0.988 | 0.764 |
| **all** | **616** | **1051** | **0.948** | **0.852** | **0.933** | **0.630** |

The weak classes (`person`, `knife`) are precisely the ones with 9 and 51 instances —
a data problem rather than a modelling one, and the reason the split below is stratified.

## Files

| File | Purpose |
| --- | --- |
| `convert_videos.py` | Re-encode recorded clips to H.264 (browser / Roboflow compatible) |
| `extract_frames.py` | Sample frames at a fixed rate to build the annotation set |
| `train_yolo_merged.py` | Fine-tune on the merged 7-class dataset, multi-label stratified split |
| `train_yolo_custom.py` | Fine-tune YOLO26n on the self-annotated dataset, non-destructive split |
| `predict_video.py` | YOLO inference on an image, video or folder |
| `predict_video_fasterrcnn.py` | EPIC-KITCHENS Faster R-CNN baseline for comparison |
| `notebooks/` | The Kaggle GPU training notebooks that produced the results above |
| `data.yaml.example` | Ultralytics dataset descriptor template |

## Dataset pipeline

The dataset was built end to end rather than downloaded:

```
record clips  ->  convert_videos.py  ->  extract_frames.py  ->  Roboflow annotation  ->  YOLO export
```

Public cooking datasets were then merged into it to broaden coverage, giving the
7-class set above.

### Multi-label stratified split

Standard stratification does not apply here: a single frame usually contains a range,
one or more pans and several burners at once, so there is no single label to stratify
on. `perform_stratified_split()` assigns each image the **rarest class it contains**,
then splits inside those groups. Without this, the 9 `person` instances end up entirely
in one side of the split and the class becomes unmeasurable.

`train_yolo_custom.py` goes one step further and **copies** rather than moves files into
a `splits/` tree, so the source export is never mutated and the run is repeatable; it
also repairs the broken relative paths (`../train/images`) that Roboflow exports
sometimes contain, and generates its own `data_train_autogen.yaml`.

### Anti-overfitting

The dataset is small, so the training configuration leans hard on regularisation:
`patience=10` early stopping, `dropout=0.15`, `weight_decay=0.001`,
`label_smoothing=0.1`, and augmentation fully disabled at training time because the
Roboflow export is already augmented (a second pass would only add redundant
distortions). The advanced variant additionally freezes the backbone (`freeze=10`),
uses `AdamW` and a cosine LR schedule.

## Baseline comparison: Faster R-CNN on EPIC-KITCHENS

`predict_video_fasterrcnn.py` runs the public
[EPIC-KITCHENS](https://epic-kitchens.github.io/) Faster R-CNN detector on the same
footage, as a reference point for a model trained on a large egocentric kitchen corpus
versus a small purpose-built one.

The checkpoint ships as a **TensorFlow 1 frozen graph**. Rather than downgrading the
whole environment, it is imported into TF2 with `tf.compat.v1.wrap_function` and pruned
down to the four detection tensors (`detection_boxes`, `detection_scores`,
`detection_classes`, `num_detections`), which makes it callable like an ordinary eager
function.

The takeaway from the comparison: EPIC-KITCHENS covers a far broader object vocabulary,
but has no notion of burner state — the very signal the fine-tuned model was built to
detect.

## Setup and running

```bash
pip install -r requirements.txt

# 1. prepare the footage
python convert_videos.py --input-dir videos
python extract_frames.py --input-dir videos --output-dir frames --fps-out 2

# 2. train (after annotating and exporting in YOLO format)
python train_yolo_merged.py --data datasets/merged/data.yaml --epochs 50
python train_yolo_custom.py --data datasets/custom/data.yaml --epochs 80

# 3. inference
python predict_video.py --weights runs_smartcam/train/weights/best.pt --source videos/clip.mp4 --conf 0.3

# 4. baseline
python predict_video_fasterrcnn.py \
  --model models/EPICKitchens-FasterRCNN-checkpoint/frozen_inference_graph.pb \
  --labels models/EPICKitchens_FasterRCNN_label_map.pbtxt \
  --video videos/clip.mp4 --output inferences/clip_fasterrcnn.mp4
```

Every script takes `--help`; all paths are relative and configurable.

## Notes

- **No dataset, footage or weights are included.** The source videos were recorded in a
  private home; the images and the trained checkpoints are not redistributable.
  `data.yaml.example` documents the expected layout so the pipeline can be reproduced
  with your own recordings.
- Training was run on Kaggle GPUs (Tesla T4); the notebooks under `notebooks/` are the
  exact ones used, with outputs cleared.
- The YOLO base checkpoints (`yolo26n.pt`, `yolo11n.pt`) are downloaded automatically by
  Ultralytics on first use.
