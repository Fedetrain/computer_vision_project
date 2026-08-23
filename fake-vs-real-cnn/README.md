# Real vs AI-Generated Faces — CNN + Self-Attention

Binary classifier telling apart photographs of real people (LFW) from faces synthesised
by GANs (StyleGAN / thispersondoesnotexist), with a self-attention layer written from
scratch and an interpretable attention map.

**Test accuracy: ~92%** on a held-out 15% split of ~24,000 images.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | `SelfAttention` layer + `build_model(use_attention=...)` |
| `dataset.py` | Loads the four source folders, splits 70/15/15, caches to a pickle |
| `train_cnn.py` | Training entry point, `--attention` switches architecture |
| `predict.py` | Single-image inference, `--attention-map` renders the heatmap |
| `models/` | Two trained checkpoints (see below) |

## Architecture

Five convolutional blocks (16 → 32 → 64 → 64 → 128 filters, each `Conv2D` → `ReLU` →
`MaxPooling2D`), then optionally the attention block, then a dense head
(64 → dropout 0.3 → 16 → sigmoid).

A 224×224 input is reduced to a 5×5×128 feature map by the five pooling stages.

### Hand-written self-attention

`SelfAttention` implements single-head scaled dot-product attention directly:

```
Q = Wq·x   K = Wk·x   V = Wv·x
scores = Q·Kᵀ / √d_k
out    = softmax(scores) · V
```

With `--attention`, the 5×5×128 feature map is reshaped into a **25-token sequence of
128-dimensional vectors**, so every spatial location attends to every other one before
the classifier head. Regularisation was tuned empirically: L2 only on the two deepest
conv blocks and the first dense layer, dropout only before the last hidden layer —
regularising every layer pushed the model into underfitting (~88%), regularising none
into overfitting, and BatchNorm actively hurt (~75%).

### Attention maps

`predict.py --attention-map` averages the attention output over the channel axis,
normalises it, upsamples the resulting 5×5 map to 224×224 and overlays it on the input
as a JET heatmap — the same presentation as Grad-CAM, applied to attention responses
rather than gradients.

**Honest result:** the attention variant did *not* beat the baseline. Accuracy stayed flat
or dropped slightly. This is reported as-is rather than hidden; the value of the block here
is interpretability, not accuracy.

## Data

The dataset is **not included** (~24k images, and the real half is redistributable only
under its own terms). Rebuild it from:

- **Real faces** — [LFW (deep-funneled)](https://vis-www.cs.umass.edu/lfw/) — ~13k images
- **AI faces** — GAN-generated portraits, e.g. bulk downloads from
  [thispersondoesnotexist.com](https://thispersondoesnotexist.com/) or any public
  StyleGAN face dataset

Label convention: `0 = AI-generated`, `1 = real`.

```bash
python dataset.py \
  --fake-dir data/stylegan --fake-limit 6000 \
  --fake-dir data/tpdne    --fake-limit 6000 \
  --real-dir data/lfw      --real-limit 3000 \
  --real-dir data/real_extra --real-limit 9000 \
  --cache data/dataset_224.pkl
```

Images are resized to 224×224 and scaled to `[0, 1]`. The 70/15/15 split is
**stratified**, so the real/fake ratio is identical in train, validation and test.

## Training

```bash
pip install -r requirements.txt

# baseline
python train_cnn.py --cache data/dataset_224.pkl --output models/cnn_baseline.keras

# with self-attention
python train_cnn.py --cache data/dataset_224.pkl --attention --output models/cnn_attention.keras
```

Adam (lr 1e-3), binary cross-entropy, batch 32, up to 20 epochs with early stopping on
`val_loss` (`patience=4`, `restore_best_weights=True`). Add `--no-plots` for headless runs.

## Inference

```bash
python predict.py --model models/cnn_baseline.keras  --image some_face.jpg
python predict.py --model models/cnn_attention.keras --image some_face.jpg --attention-map
```

## Why the checkpoints are committed

`models/cnn_baseline.keras` (4.0 MB) and `models/cnn_attention.keras` (4.6 MB) are kept in
the repository on purpose:

- the training data cannot be redistributed, so without them nothing in this project is
  runnable by a reader;
- they are small enough for plain git (8.6 MB total, no LFS needed);
- they contain no personal data — the archives hold only the layer graph and the weight
  tensors, with no filesystem paths.

`cnn_attention.keras` needs `custom_objects={"SelfAttention": SelfAttention}` to
deserialise; `predict.py` passes it automatically via `model.CUSTOM_OBJECTS`.
