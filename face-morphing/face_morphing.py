"""Face morphing pipeline over N images.

Pipeline
--------
1. Face detection with a Haar cascade (largest detection wins).
2. Global affine alignment of every image onto the first one.
3. 68 facial landmarks with dlib's shape predictor, plus the 4 image corners
   so that the triangulation also covers the background.
4. Delaunay triangulation (cv.Subdiv2D) on the landmark set.
5. Piecewise-affine warping implemented from scratch with backward mapping:
   for every triangle we build the 3x3 affine matrix, invert it, apply it to the
   pixel coordinates inside the triangle mask and feed the resulting coordinate
   maps to cv.remap. No cv.warpAffine on triangle patches.
6. Blending of the two warped frames: cross-dissolve, alpha feathering over the
   convex hull of the face, or Poisson blending (cv.seamlessClone).
7. Face averaging: warp every image onto the mean landmark shape and average.
"""

import argparse
import os
from typing import List, Optional, Sequence, Tuple

import cv2 as cv
import dlib
import imageio.v2 as imageio
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CASCADE = os.path.join(BASE_DIR, "haarcascade_frontalface_alt.xml")
DEFAULT_PREDICTOR = os.path.join(BASE_DIR, "shape_predictor_68_face_landmarks.dat")
DEFAULT_INPUT_FOLDER = os.path.join(BASE_DIR, "images")


def init_cascade_classifier(cascade_path: str = DEFAULT_CASCADE):
    face_cascade = cv.CascadeClassifier()
    if not face_cascade.load(cv.samples.findFile(cascade_path)):
        raise FileNotFoundError(f"Could not load the cascade classifier: {cascade_path}")
    return face_cascade


def load_images(folder: str) -> List[np.ndarray]:
    """Load every image in the folder, sorted alphabetically (morphing order)."""
    if not os.path.isdir(folder):
        print(f"Folder not found: {folder}")
        return []

    image_files = [f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    image_files.sort()

    images = []
    print(f"Loading images from '{folder}':")
    for name in image_files:
        img = cv.imread(os.path.join(folder, name))
        if img is not None:
            images.append(img)
            print(f" - loaded: {name}")
        else:
            print(f" - failed to load: {name}")
    return images


def align_faces(reference: np.ndarray, image: np.ndarray, face_cascade) -> Optional[np.ndarray]:
    """Affinely align `image` onto `reference` using the two face bounding boxes."""
    gray_ref = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
    gray_img = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    faces_ref = face_cascade.detectMultiScale(gray_ref, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
    faces_img = face_cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

    # Some pictures yield more than one detection: keep the largest box, which is
    # almost always the intended subject.
    if len(faces_ref) > 1:
        faces_ref = [max(faces_ref, key=lambda rect: rect[2] * rect[3])]
    if len(faces_img) > 1:
        faces_img = [max(faces_img, key=lambda rect: rect[2] * rect[3])]

    if len(faces_ref) == 0 or len(faces_img) == 0:
        print("Error: no face found in one or both images.")
        return None

    x1, y1, w1, h1 = faces_ref[0]
    x2, y2, w2, h2 = faces_img[0]

    # Three corresponding corners are enough to define an affine transform.
    pts_ref = np.float32([[x1, y1], [x1 + w1, y1], [x1, y1 + h1]])
    pts_img = np.float32([[x2, y2], [x2 + w2, y2], [x2, y2 + h2]])

    matrix = cv.getAffineTransform(pts_img, pts_ref)

    return cv.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        borderMode=cv.BORDER_REPLICATE,
    )


def get_landmarks_and_triangles(img: np.ndarray, shape_predictor, face_cascade):
    """Return (triangle index list, landmark list, detected boxes).

    The triangle list stores *indices* into the landmark list rather than raw
    coordinates: cv.Subdiv2D does not guarantee a stable triangle ordering, so
    two images would otherwise end up with mismatched triangulations.
    """
    height, width = img.shape[:2]
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    boxes = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

    # Subdiv2D needs the rectangle the triangulation lives in; using the whole
    # image lets us triangulate the background too.
    subdiv = cv.Subdiv2D((0, 0, width, height))

    if len(boxes) == 0:
        print("No face detected.")
        return None, None, None
    boxes = [max(boxes, key=lambda r: r[2] * r[3])]

    x, y, w, h = boxes[0]

    # dlib's predictor wants a dlib.rectangle, so rebuild it from the OpenCV box.
    dlib_rect = dlib.rectangle(x, y, x + w, y + h)
    landmarks = shape_predictor(gray, dlib_rect)

    # dlib.full_object_detection is immutable: convert to a list so we can append
    # the four image corners.
    landmarks_list = list(landmarks.parts())
    landmarks_list.append(dlib.point(0, 0))
    landmarks_list.append(dlib.point(0, height - 1))
    landmarks_list.append(dlib.point(width - 1, 0))
    landmarks_list.append(dlib.point(width - 1, height - 1))

    # Subdiv2D requires float coordinates.
    points = np.array([(pt.x, pt.y) for pt in landmarks_list], dtype=np.float32)
    subdiv.insert(points)

    triangles = np.array(subdiv.getTriangleList(), dtype=np.int32)

    point_to_index = {(pt.x, pt.y): i for i, pt in enumerate(landmarks_list)}

    triangle_indices = []
    for t in triangles:
        pts = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        # Guard against the rare vertex that is not in the dictionary.
        if all(pt in point_to_index for pt in pts):
            triangle_indices.append([point_to_index[pt] for pt in pts])

    return triangle_indices, landmarks_list, boxes


def interpolate_landmarks(landmarks_src, landmarks_dst, num_steps: int):
    """Linearly interpolate the two landmark sets: L(t) = (1 - t) * src + t * dst."""
    src_points = np.array([(pt.x, pt.y) for pt in landmarks_src])
    dst_points = np.array([(pt.x, pt.y) for pt in landmarks_dst])

    intermediate = []
    for i in range(num_steps):
        t = i / num_steps
        intermediate.append((1 - t) * src_points + t * dst_points)

    return intermediate


def piecewise_affine_warp(image: np.ndarray, landmarks_src, intermediate_landmarks, triangle_indices):
    """Warp `image` onto every intermediate landmark shape (backward mapping).

    For each triangle we compute the forward affine matrix A, promote it to
    homogeneous 3x3 coordinates, invert it, and use the inverse to look up the
    source position of every destination pixel inside the triangle mask. The
    resulting (x_map, y_map) pair is then resampled once with cv.remap.
    """
    rows, cols = image.shape[:2]

    # Identity coordinate maps: every pixel initially samples itself.
    x_map_base, y_map_base = np.meshgrid(
        np.arange(cols, dtype=np.float32),
        np.arange(rows, dtype=np.float32),
    )

    warped_frames = []

    for target_landmarks in intermediate_landmarks:
        x_map = x_map_base.copy()
        y_map = y_map_base.copy()

        for tri in triangle_indices:
            src_triangle = np.float32([[landmarks_src[i].x, landmarks_src[i].y] for i in tri])
            dst_triangle = np.float32([target_landmarks[i] for i in tri])

            # Binary mask of the destination triangle: it selects the pixels the
            # transform has to be applied to (this is what makes the warp
            # piecewise instead of global).
            mask = np.zeros((rows, cols), dtype=np.uint8)
            cv.fillConvexPoly(mask, src_triangle.astype(np.int32), 255)

            affine = cv.getAffineTransform(src_triangle, dst_triangle)

            # Backward mapping needs the inverse, so promote the 2x3 matrix to 3x3.
            affine_homogeneous = np.vstack([affine, [0, 0, 1]])
            affine_inv = np.linalg.inv(affine_homogeneous)

            rows_idx, cols_idx = np.where(mask == 255)

            # Apply the inverse transform to the triangle pixels only.
            coords = affine_inv @ np.vstack(
                [cols_idx, rows_idx, np.ones(rows_idx.shape[0])]
            )

            x_map[rows_idx, cols_idx] = coords[0, :].astype(np.float32)
            y_map[rows_idx, cols_idx] = coords[1, :].astype(np.float32)

        warped_frames.append(cv.remap(image, x_map, y_map, interpolation=cv.INTER_LINEAR))

    return warped_frames


def _ensure_odd(value: int) -> int:
    if value < 1:
        return 1
    return value if value % 2 == 1 else value + 1


def _face_mask_from_landmarks(landmarks: np.ndarray, shape: Tuple[int, int, int], blur_radius: int = 41):
    """Soft mask over the convex hull of the 68 facial landmarks."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    # The first 68 points are the facial landmarks, the last 4 are image corners.
    hull = cv.convexHull(np.array(landmarks[:68], dtype=np.int32))
    cv.fillConvexPoly(mask, hull, 255)

    blur_radius = _ensure_odd(blur_radius)
    if blur_radius > 1:
        mask = cv.GaussianBlur(mask, (blur_radius, blur_radius), 0)

    return mask


def _blend_cross_dissolve(img1: np.ndarray, img2: np.ndarray, t: float) -> np.ndarray:
    return cv.addWeighted(img1, 1 - t, img2, t, 0)


def _blend_alpha_feathering(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    result = img1.astype(np.float32) * (1.0 - alpha) + img2.astype(np.float32) * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def _blend_poisson(src_warped: np.ndarray, dest_img: np.ndarray, mask: np.ndarray, center: Tuple[int, int]) -> np.ndarray:
    if np.count_nonzero(mask) == 0:
        return dest_img
    return cv.seamlessClone(src_warped, dest_img, mask, center, cv.NORMAL_CLONE)


def blend_frames(
    img1: np.ndarray,
    img2: np.ndarray,
    t: float,
    landmarks: np.ndarray,
    method: str,
    feather_blur: int,
) -> np.ndarray:
    method = method.lower()

    if method == "cross_dissolve":
        return _blend_cross_dissolve(img1, img2, t)

    mask = _face_mask_from_landmarks(landmarks, img1.shape, blur_radius=feather_blur)

    if method == "alpha_feathering":
        return _blend_alpha_feathering(img1, img2, mask)

    if method == "poisson":
        mixed_source = _blend_cross_dissolve(img1, img2, t)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return mixed_source
        center = (int(np.mean(xs)), int(np.mean(ys)))
        return _blend_poisson(mixed_source, img2, mask, center)

    raise ValueError("Unsupported blending method. Use: cross_dissolve, alpha_feathering, poisson")


def preprocess_images(
    images: Sequence[np.ndarray],
    shape_predictor,
    face_cascade,
    fx: float = 0.6,
    fy: float = 0.6,
):
    """Resize, align on the first image, then extract landmarks and triangles."""
    processed_images = []
    all_landmarks = []
    all_triangles = []

    base_img = cv.resize(images[0], dsize=(0, 0), fx=fx, fy=fy)
    base_triangles, base_landmarks, _ = get_landmarks_and_triangles(base_img, shape_predictor, face_cascade)

    if base_landmarks is None:
        raise RuntimeError("Could not process the base image. Aborting.")

    processed_images.append(base_img)
    all_landmarks.append(base_landmarks)
    all_triangles.append(base_triangles)

    for i in range(1, len(images)):
        print(f"Processing image {i + 1}/{len(images)}...")
        current = cv.resize(images[i], dsize=(0, 0), fx=fx, fy=fy)
        aligned = align_faces(base_img, current, face_cascade)

        if aligned is None:
            print(f"Alignment failed for image {i + 1}, skipping it.")
            continue

        triangles, landmarks, _ = get_landmarks_and_triangles(aligned, shape_predictor, face_cascade)

        if landmarks is None:
            print(f"No landmarks found for image {i + 1}, skipping it.")
            continue

        processed_images.append(aligned)
        all_landmarks.append(landmarks)
        all_triangles.append(triangles)

    return processed_images, all_landmarks, all_triangles


def morph_sequence(
    processed_images,
    all_landmarks,
    all_triangles,
    num_steps: int = 50,
    blend_method: str = "cross_dissolve",
    feather_blur: int = 41,
):
    """Morph every consecutive pair of images and return the full frame list."""
    blended_frames = []

    for i in range(len(processed_images) - 1):
        print(f"Morphing image {i + 1} into image {i + 2}...")

        img_src = processed_images[i]
        img_dst = processed_images[i + 1]

        # Both images are warped towards the same intermediate shapes, from
        # opposite ends: frame k of one is blended with frame N-1-k of the other.
        landmarks_src_to_dst = interpolate_landmarks(all_landmarks[i], all_landmarks[i + 1], num_steps)
        landmarks_dst_to_src = interpolate_landmarks(all_landmarks[i + 1], all_landmarks[i], num_steps)

        frames_src = piecewise_affine_warp(img_src, all_landmarks[i], landmarks_src_to_dst, all_triangles[i])
        frames_dst = piecewise_affine_warp(img_dst, all_landmarks[i + 1], landmarks_dst_to_src, all_triangles[i + 1])

        for k in range(num_steps):
            t = k / num_steps
            blended_frames.append(
                blend_frames(
                    frames_src[k],
                    frames_dst[num_steps - 1 - k],
                    t=t,
                    landmarks=landmarks_src_to_dst[k],
                    method=blend_method,
                    feather_blur=feather_blur,
                )
            )

    return blended_frames


def save_outputs(frames_bgr: Sequence[np.ndarray], gif_path: str, video_path: str, fps: int = 10, gif_duration: float = 0.1):
    if not frames_bgr:
        raise RuntimeError("No frame to save.")

    for path in (gif_path, video_path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    height, width = frames_bgr[0].shape[:2]
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    video_out = cv.VideoWriter(video_path, fourcc, fps, (width, height))

    gif_frames = []
    for frame in frames_bgr:
        video_out.write(frame)
        gif_frames.append(cv.cvtColor(frame, cv.COLOR_BGR2RGB))

    video_out.release()
    imageio.mimsave(gif_path, gif_frames, duration=gif_duration)


def _mean_landmarks(landmark_sets):
    arr = np.array([[(pt.x, pt.y) for pt in lm] for lm in landmark_sets], dtype=np.float32)
    return np.mean(arr, axis=0)


def face_average(processed_images: Sequence[np.ndarray], all_landmarks, all_triangles) -> Optional[np.ndarray]:
    """Warp every face onto the mean shape, then average the pixels."""
    if len(processed_images) < 2:
        return None

    mean_shape = _mean_landmarks(all_landmarks)

    warped_images = [
        piecewise_affine_warp(img, landmarks, [mean_shape], triangles)[0].astype(np.float32)
        for img, landmarks, triangles in zip(processed_images, all_landmarks, all_triangles)
    ]

    mean_face = np.mean(np.stack(warped_images, axis=0), axis=0)
    return np.clip(mean_face, 0, 255).astype(np.uint8)


def load_shape_predictor(predictor_path: str = DEFAULT_PREDICTOR):
    if not os.path.exists(predictor_path):
        raise FileNotFoundError(
            "Missing shape predictor. Download 'shape_predictor_68_face_landmarks.dat' from "
            "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 and place it "
            "in the project folder (see README)."
        )
    return dlib.shape_predictor(predictor_path)


def run_pipeline(
    input_folder: str,
    output_folder: str,
    num_steps: int,
    blend_method: str,
    feather_blur: int,
    fx: float = 0.6,
    fy: float = 0.6,
):
    shape_predictor = load_shape_predictor()
    face_cascade = init_cascade_classifier()

    images = load_images(input_folder)
    if len(images) < 2:
        raise RuntimeError(f"At least two images are required in '{input_folder}'.")

    processed_images, all_landmarks, all_triangles = preprocess_images(
        images, shape_predictor, face_cascade, fx=fx, fy=fy
    )

    if len(processed_images) < 2:
        raise RuntimeError("Not enough valid images left after preprocessing.")

    frames_bgr = morph_sequence(
        processed_images,
        all_landmarks,
        all_triangles,
        num_steps=num_steps,
        blend_method=blend_method,
        feather_blur=feather_blur,
    )

    gif_path = os.path.join(output_folder, "morphing_sequence.gif")
    video_path = os.path.join(output_folder, "morphing_video.mp4")
    save_outputs(frames_bgr, gif_path=gif_path, video_path=video_path)

    mean_face = face_average(processed_images, all_landmarks, all_triangles)
    average_path = None
    if mean_face is not None:
        average_path = os.path.join(output_folder, "average_face.png")
        cv.imwrite(average_path, mean_face)

    return {
        "gif": gif_path,
        "video": video_path,
        "average": average_path,
        "valid_images": len(processed_images),
    }


def generate_face_average(input_folder: str, output_path: str, fx: float = 0.6, fy: float = 0.6):
    shape_predictor = load_shape_predictor()
    face_cascade = init_cascade_classifier()

    images = load_images(input_folder)
    if len(images) < 2:
        raise RuntimeError(f"At least two images are required in '{input_folder}'.")

    processed_images, all_landmarks, all_triangles = preprocess_images(
        images, shape_predictor, face_cascade, fx=fx, fy=fy
    )

    mean_face = face_average(processed_images, all_landmarks, all_triangles)
    if mean_face is None:
        raise RuntimeError("Could not compute the average face with the available images.")

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    cv.imwrite(output_path, mean_face)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Face morphing with multiple blending modes and face averaging")
    parser.add_argument("--input", default=DEFAULT_INPUT_FOLDER, help="Input image folder")
    parser.add_argument("--output", default=BASE_DIR, help="Output folder")
    parser.add_argument("--steps", type=int, default=50, help="Number of steps between each pair")
    parser.add_argument(
        "--blend",
        default="cross_dissolve",
        choices=["cross_dissolve", "alpha_feathering", "poisson"],
        help="Blending method",
    )
    parser.add_argument("--blur", type=int, default=41, help="Blur radius for alpha feathering")
    args = parser.parse_args()

    print("Starting face morphing pipeline...")
    outputs = run_pipeline(
        input_folder=args.input,
        output_folder=args.output,
        num_steps=args.steps,
        blend_method=args.blend,
        feather_blur=args.blur,
    )
    print("Morphing completed")
    print(f"Video: {outputs['video']}")
    print(f"GIF:   {outputs['gif']}")
    if outputs["average"]:
        print(f"Average face: {outputs['average']}")


if __name__ == "__main__":
    main()
