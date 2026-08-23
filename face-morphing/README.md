# Face Morphing

A complete face morphing pipeline over N images, with the piecewise-affine warping
written from scratch instead of delegated to a library call.

## What it does

Given a folder of face photographs (sorted alphabetically), the pipeline produces a
smooth morphing animation from the first face to the last one, plus the *average
face* of the whole set.

## Pipeline

| Step | Technique |
| --- | --- |
| 1. Detection | Haar cascade (`haarcascade_frontalface_alt.xml`), largest box wins |
| 2. Alignment | Global affine transform mapping each face box onto the first image's |
| 3. Landmarks | dlib 68-point shape predictor + the 4 image corners |
| 4. Triangulation | Delaunay via `cv.Subdiv2D`, stored as **landmark indices** |
| 5. Warping | Piecewise-affine, backward mapping, implemented manually |
| 6. Blending | Cross-dissolve, alpha feathering, or Poisson (`cv.seamlessClone`) |
| 7. Averaging | Warp every face onto the mean shape, then average pixels |

### The interesting part: warping written from scratch

`piecewise_affine_warp()` does not call `cv.warpAffine` on triangle patches. For each
Delaunay triangle it:

1. builds the forward affine matrix `A` from the source to the destination triangle;
2. promotes it to homogeneous 3×3 coordinates and **inverts** it;
3. selects the pixel coordinates inside the triangle via a filled-polygon mask;
4. applies `A⁻¹` to those coordinates to find, for every destination pixel, where it
   should sample from in the source (**backward mapping**, which leaves no holes);
5. writes the results into a full-frame `(x_map, y_map)` pair.

Only after every triangle has contributed does a single `cv.remap` resample the
image. Building the maps first and resampling once keeps the warp seam-free across
triangle boundaries.

Two other details worth pointing out:

- **The triangulation is stored as indices, not coordinates.** `cv.Subdiv2D` gives no
  ordering guarantee, so two images would otherwise get inconsistent triangle sets and
  the morph would tear. A `(x, y) -> landmark index` dictionary fixes the correspondence.
- **The 4 image corners are appended to the 68 landmarks**, so the triangulation covers
  the background too and the whole frame morphs, not just the face region.

## Setup

```bash
pip install -r requirements.txt
```

Then download the dlib landmark model (99 MB, not included in this repository):

```bash
curl -LO http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2
# place shape_predictor_68_face_landmarks.dat next to face_morphing.py
```

> On Windows, `dlib` is easiest to install from a prebuilt wheel matching your Python
> version, or via `conda install -c conda-forge dlib`.

## Running

Put at least two frontal face photographs into an `images/` folder, then:

```bash
# CLI
python face_morphing.py --input images --output out --steps 50 --blend cross_dissolve
python face_morphing.py --input images --output out --blend alpha_feathering --blur 41
python face_morphing.py --input images --output out --blend poisson

# GUI (Tkinter, runs the pipeline on a background thread)
python face_morphing_gui.py
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--input` | `images/` | Folder of source images |
| `--output` | script folder | Where the GIF, MP4 and average face are written |
| `--steps` | `50` | Interpolation steps between each consecutive pair |
| `--blend` | `cross_dissolve` | `cross_dissolve`, `alpha_feathering` or `poisson` |
| `--blur` | `41` | Gaussian radius of the feathering mask (forced to odd) |

Outputs: `morphing_sequence.gif`, `morphing_video.mp4`, `average_face.png`.

## Blending modes

- **`cross_dissolve`** — global `addWeighted` between the two warped frames. Simplest,
  and the most stable when the two faces are similar in tone.
- **`alpha_feathering`** — a soft mask built from the convex hull of the 68 landmarks,
  Gaussian-blurred, so the second face is composited only over the face region with a
  gradual falloff at the border.
- **`poisson`** — gradient-domain blending through `cv.seamlessClone`, which matches the
  illumination of the destination image. Best when the two shots have different lighting.

## Notes

- No sample images are included: the original inputs were personal photographs.
  Any two frontal, similarly framed portraits will work.
- Images are downscaled to 60% (`fx=fy=0.6`) before processing; the cost of the warp is
  dominated by the per-triangle mask, which is quadratic in resolution.
