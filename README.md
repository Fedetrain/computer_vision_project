# Computer Vision Projects

Four self-contained computer vision projects — geometric image warping, deep learning,
classic feature engineering and object detection — each built around one technique
implemented rather than imported.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-111F68)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Projects

| Project | Key technique | Stack | Result |
| --- | --- | --- | --- |
| [**Face Morphing**](./face-morphing) | Piecewise-affine warping written from scratch (backward mapping) | OpenCV, dlib, NumPy, Tkinter | N-image morph sequence + average face, 3 blending modes |
| [**Real vs AI Faces — CNN**](./fake-vs-real-cnn) | Hand-written self-attention layer + interpretable attention maps | TensorFlow/Keras, scikit-learn | **~92%** test accuracy on ~24k images |
| [**Real vs AI Faces — LBP**](./fake-vs-real-lbp) | Local Binary Patterns + subject-disjoint split | scikit-image, scikit-learn, pandas | ~99% with the best descriptor configuration |
| [**Smart Cam**](./smartcam-kitchen-detection) | Self-collected dataset + YOLO fine-tuning vs Faster R-CNN | Ultralytics YOLO, PyTorch, TensorFlow | **mAP@50 = 0.933**, mAP@50-95 = 0.630 |

> Projects 2 and 3 attack the **same classification problem two different ways** — deep
> learning versus classic feature engineering. See [the comparison](#deep-learning-vs-feature-engineering) below.

---

## 1. Face Morphing

**[`face-morphing/`](./face-morphing)** — Smooth morphing between N face images, plus the
average face of the whole set.

Haar cascade detection → global affine alignment → 68 dlib landmarks (plus the 4 image
corners) → Delaunay triangulation → piecewise-affine warping → blending.

**The interesting idea.** The warping is not a library call. For every Delaunay triangle
the code builds the forward affine matrix, promotes it to homogeneous 3×3 coordinates,
**inverts it**, and applies the inverse to the pixel coordinates inside the triangle mask
— *backward mapping*, so no destination pixel is left unfilled. Every triangle writes into
a shared full-frame coordinate map, and a single `cv.remap` resamples the image at the end,
which keeps the result seam-free across triangle boundaries.

Two subtleties that make the difference between a working morph and a torn one:
the triangulation is stored as **landmark indices** (because `cv.Subdiv2D` guarantees no
triangle ordering, so raw coordinates would desynchronise the two images), and the four
image corners are added to the landmark set so the background morphs too.

Three blending strategies are implemented and selectable: cross-dissolve, alpha feathering
over the Gaussian-blurred convex hull of the face, and Poisson blending via
`cv.seamlessClone` for shots with mismatched lighting.

```bash
python face_morphing.py --input images --output out --steps 50 --blend poisson
python face_morphing_gui.py   # Tkinter front-end, pipeline runs on a worker thread
```

---

## 2. Real vs AI-Generated Faces — CNN + Self-Attention

**[`fake-vs-real-cnn/`](./fake-vs-real-cnn)** — Telling apart photographs of real people
(LFW) from GAN-generated portraits (StyleGAN / thispersondoesnotexist).

Custom CNN: five convolutional blocks (16→32→64→64→128), an optional self-attention
block, then a dense head. ~24,000 images at 224×224, stratified 70/15/15 split, Adam,
binary cross-entropy, early stopping on `val_loss` with best-weight restore.

**The interesting idea.** The self-attention layer is written by hand — three dense
projections for Q/K/V, a scaled dot-product score matrix, softmax, weighted sum of the
values. The 5×5×128 feature map coming out of the conv trunk is reshaped into a
**25-token sequence**, so every spatial location attends to every other one before
classification. The attention response is then rendered Grad-CAM style: averaged over
channels, normalised, upsampled to 224×224 and overlaid on the input, which makes the
model's focus directly inspectable.

**Result: ~92% test accuracy.** Reported honestly: the attention variant did *not*
outperform the baseline — accuracy stayed flat or dipped slightly. What it bought was
interpretability, not accuracy. The regularisation recipe was found empirically:
L2 on the deepest blocks only, dropout on one layer only; regularising everything gave
underfitting (~88%), regularising nothing gave overfitting, and BatchNorm made it worse (~75%).

```bash
python train_cnn.py --cache data/dataset_224.pkl --attention --output models/cnn_attention.keras
python predict.py --model models/cnn_attention.keras --image face.jpg --attention-map
```

Both trained checkpoints are committed (8.6 MB total) so the classifier can be run
without rebuilding the dataset.

---

## 3. Real vs AI-Generated Faces — Local Binary Patterns

**[`fake-vs-real-lbp/`](./fake-vs-real-lbp)** — The same task with no neural network:
LBP texture histograms feeding Random Forest, Logistic Regression and LinearSVC.

Real faces are detected and cropped to 150×150 with a Haar cascade to match the
pre-cropped synthetic set; two LBP descriptors (P=8 and P=256, `uniform` or `default`)
are turned into normalised histograms; 12 model configurations are trained and compared
(3 classifiers × 2 descriptors × with/without standardisation).

**The interesting idea.** The split is **subject-disjoint**. LFW contains many photographs
of the same person, so an image-level split leaks identities across train and test and the
classifier can score beautifully by recognising *faces* rather than the real/synthetic
texture signature. The split is instead performed over unique subject IDs (the folder name,
LFW's identity convention), and boolean masks then select every image of the chosen
subjects. That single decision is the difference between a benchmark and a number.

Best configuration reaches ~99% accuracy: `P=256, uniform` (258 bins — rich but bounded)
paired with `P=8, default` (256 codes — the only tractable `default` setting, since
`2^256` patterns cannot be represented at all). The alternative assignment is available
through the same CLI flag for comparison.

```bash
python train_lbp.py --real-dir data/lfw-deepfunneled --fake-dir data/fake_cropped --config inverted
python predict.py --image face.jpg --artifacts artifacts/inverted
```

---

## 4. Smart Cam — Kitchen Object Detection

**[`smartcam-kitchen-detection/`](./smartcam-kitchen-detection)** — Detecting cookware and,
more importantly, **cooktop state** from video.

Classes: `pan`, `pot`, `range`, `burner_on`, `person`, `knife`, `burner_off`. The class
set is state-aware by design — `burner_on` / `burner_off` describe whether the cooker is
active, which is the signal a safety application actually needs.

**The interesting idea.** The dataset is built from nothing: clips are recorded,
re-encoded to H.264, sampled into frames, annotated by hand in Roboflow and exported in
YOLO format, then merged with public cooking datasets. Because a single frame carries
several labels at once, standard stratification does not apply — so each image is assigned
the **rarest class it contains** and the split happens inside those groups. Without it the
9 `person` instances land entirely on one side and the class becomes unmeasurable.

The fine-tuned model is then benchmarked against the public **EPIC-KITCHENS Faster R-CNN**,
which ships as a TensorFlow 1 frozen graph — loaded into TF2 via
`tf.compat.v1.wrap_function` and pruned to its four detection tensors instead of
downgrading the environment. EPIC-KITCHENS knows far more objects; it knows nothing about
burner state.

**Results** (validation, 616 images / 1051 instances, trained on Kaggle T4):

| Metric | Value |
| --- | --- |
| mAP@50 | **0.933** |
| mAP@50-95 | **0.630** |
| Precision | 0.948 |
| Recall | 0.852 |

Per-class numbers are in the [project README](./smartcam-kitchen-detection#classes).

---

## Deep learning vs feature engineering

Projects 2 and 3 solve the identical problem — *is this face real or synthetic?* — from
opposite directions, which makes them useful to read side by side:

| | CNN (project 2) | LBP (project 3) |
| --- | --- | --- |
| Representation | Learned end to end | Hand-designed texture descriptor |
| Input | Full 224×224 image | 150×150 cropped face, grayscale histogram |
| Parameters | ~10⁶ learned weights | 10–258 histogram bins |
| Training cost | GPU, tens of minutes | CPU, seconds once features are extracted |
| Interpretability | Attention overlay | Every bin has a defined meaning |
| Split discipline | Stratified by class | **Subject-disjoint** (identity leakage is the real risk) |
| Reported accuracy | ~92% | ~99% |

The apparent win of the classic method is worth reading carefully rather than at face
value: the two projects use different data cuts and the LBP dataset is imbalanced
(~13k real vs ~20k fake), so the numbers are not directly comparable. What the pair does
demonstrate is that GAN faces of that generation carry a strong, *low-level texture*
signature — exactly what LBP is built to capture — and that a well-chosen descriptor with a
leak-free evaluation protocol can rival a network that costs orders of magnitude more to train.

---

## Note on data

**No datasets, media or heavy model files are included in this repository** — for privacy
(the original inputs included personal photographs and footage recorded in a private home)
and for size. Every project documents how to obtain or rebuild its data:

| Resource | Where to get it | Used by |
| --- | --- | --- |
| dlib 68-landmark predictor (99 MB) | [`shape_predictor_68_face_landmarks.dat.bz2`](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) | Face Morphing |
| Face images for morphing | Any two or more frontal portraits | Face Morphing |
| LFW (deep-funneled) real faces | [vis-www.cs.umass.edu/lfw](https://vis-www.cs.umass.edu/lfw/) | CNN, LBP |
| GAN-generated faces | [thispersondoesnotexist.com](https://thispersondoesnotexist.com/) or any public StyleGAN face set | CNN, LBP |
| Kitchen detection dataset | Rebuild with the provided pipeline; `data.yaml.example` documents the layout | Smart Cam |
| EPIC-KITCHENS Faster R-CNN | [epic-kitchens.github.io](https://epic-kitchens.github.io/) | Smart Cam |
| YOLO base checkpoints | Downloaded automatically by Ultralytics | Smart Cam |

The only binary artifacts committed are the two 4 MB Keras checkpoints in
`fake-vs-real-cnn/models/`, kept because the training data is not redistributable and
they are what makes that project runnable — see
[the rationale](./fake-vs-real-cnn#why-the-checkpoints-are-committed).

---

## Repository layout

```
computer_vision_project/
├── face-morphing/                 # Piecewise-affine warping, blending, face averaging
├── fake-vs-real-cnn/              # CNN + hand-written self-attention
├── fake-vs-real-lbp/              # LBP descriptors + shallow classifiers
├── smartcam-kitchen-detection/    # YOLO fine-tuning + Faster R-CNN baseline
├── LICENSE
└── README.md
```

Each subfolder has its own `README.md` and `requirements.txt`; install per project rather
than globally, since the TensorFlow and PyTorch stacks are best kept apart.

## License

[MIT](./LICENSE) © 2026 Federico Traina
