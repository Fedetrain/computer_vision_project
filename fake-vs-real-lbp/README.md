# Real vs AI-Generated Faces — Local Binary Patterns

The same problem as [`../fake-vs-real-cnn`](../fake-vs-real-cnn), solved with classic
feature engineering instead of deep learning: LBP texture descriptors feeding three
shallow classifiers, evaluated under a **subject-disjoint** split.

## Files

| File | Purpose |
| --- | --- |
| `train_lbp.py` | Feature extraction, subject-disjoint split, model grid, best-model export |
| `predict.py` | Single-image inference with a trained artifact bundle |
| `haarcascade_frontalface_alt.xml` | OpenCV face detector used to crop the real faces |

## Method

1. **Preprocessing.** The AI-generated set is already cropped to 150×150; the real
   images are not, so a Haar cascade detects the face, crops it and resizes it to the
   same 150×150. Images with zero or more than one detection are discarded rather than
   guessed.
2. **Features.** Two LBP descriptors per grayscale face, each turned into a normalised
   histogram (`density=True`):
   - `uniform` keeps only patterns with at most two 0↔1 transitions and bins everything
     else together → `P + 2` bins;
   - `default` produces `2^P` codes → tractable only for `P = 8` (256 bins).
3. **Split.** 60/20/20 over **unique subject IDs**, not over images.
4. **Models.** Random Forest, Logistic Regression and LinearSVC, each trained with and
   without `StandardScaler`, on both descriptors — 12 combinations. The best on
   validation is refit and evaluated on test.

### The interesting part: subject-disjoint splitting

LFW contains many photographs of the same person. A naive image-level split puts
different shots of the same face in both train and test, and the classifier can score
extremely well by recognising *identities* rather than the real/synthetic texture
difference — textbook data leakage.

`split_by_subject()` splits over `np.unique(subjects)` (the subject is the enclosing
folder name, LFW's identity convention) and then uses `np.isin` to build boolean masks
selecting every image of the chosen subjects. No identity can appear in two splits, so
the reported accuracy measures what it claims to measure.

### The `--config` flag

The two descriptors can be assigned methods in two ways, and the choice matters a lot:

| `--config` | P=8 | P=256 | Outcome |
| --- | --- | --- | --- |
| `normal` | `uniform` (10 bins) | `default` (256 bins) | Best: Logistic Regression on P8 uniform. The P256 default descriptor performs poorly — `2^256` codes cannot be represented, `float64` overflows and the LBP values come back as large negatives. |
| `inverted` | `default` (256 bins) | `uniform` (258 bins) | Substantially better: **every standardised model lands around 99%**, best being standardised Logistic Regression on P256 uniform. |

The `inverted` configuration wins because `P=256, uniform` yields a rich but bounded
258-bin descriptor, while `P=8, default` stays at a manageable 256 codes. This was a
manual code edit in the original version; it is now a CLI flag.

## Setup and running

```bash
pip install -r requirements.txt

# Real faces: LFW deep-funneled, one folder per identity
# Fake faces: any GAN face set, pre-cropped to 150x150
python train_lbp.py --real-dir data/lfw-deepfunneled --fake-dir data/fake_cropped --config normal
python train_lbp.py --real-dir data/lfw-deepfunneled --fake-dir data/fake_cropped --config inverted
```

Extracted features and the split are cached under `artifacts/<config>/` and reused on
the next run; pass `--rebuild` to recompute them. The run writes `best_model.pkl`,
`scaler.pkl` (only if the winning model uses standardisation) and `descriptor.txt`.

```bash
python predict.py --image face.jpg --artifacts artifacts/normal
# images taken straight from the fake dataset are already 150x150:
python predict.py --image fake_sample.png --artifacts artifacts/normal --no-resize
```

## Notes and limitations

- The dataset is **not included**. Real faces: [LFW deep-funneled](https://vis-www.cs.umass.edu/lfw/).
- The original dataset was imbalanced (~13k real vs ~20k fake), which likely inflates
  the apparent accuracy of the majority class.
- Every "subject" in the fake set is effectively unique, so the subject-disjoint
  constraint is only binding on the real half — which is exactly where the leakage risk was.
