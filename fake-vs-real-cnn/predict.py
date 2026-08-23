"""Classify a single face image as real or AI-generated.

Optionally renders the attention map of the self-attention model, Grad-CAM style:
the 5x5 attention tokens are averaged over the channel axis, normalised, upscaled
to the input resolution and overlaid on the original image.

Usage:
    python predict.py --model models/cnn_baseline.keras --image face.jpg
    python predict.py --model models/cnn_attention.keras --image face.jpg --attention-map
"""

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from model import CUSTOM_OBJECTS, SelfAttention


def load_and_prepare_image(image_path, img_size=(224, 224)):
    """Load a BGR image, resize it and scale it to [0, 1] like during training."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load the image at {image_path}")

    img = cv2.resize(img, img_size)
    return img.astype("float32") / 255.0


def predict_image(model, img):
    # The model expects a batch dimension.
    probability = float(model.predict(np.expand_dims(img, axis=0))[0][0])
    label = "Real" if probability > 0.5 else "AI-generated"
    confidence = probability if probability > 0.5 else 1.0 - probability
    return probability, label, confidence


def visualize_attention(model, img, img_size=(224, 224)):
    """Overlay the self-attention response on the input image."""
    attention_layer = next((l for l in model.layers if isinstance(l, SelfAttention)), None)
    if attention_layer is None:
        print("No SelfAttention layer in this model: use the model trained with --attention.")
        return

    attention_model = tf.keras.Model(
        inputs=model.input,
        outputs=[attention_layer.output, model.output],
    )

    attention_output, prediction = attention_model.predict(np.expand_dims(img, axis=0))

    # Average the attention tokens over the channel axis and normalise to [0, 1].
    weights = np.mean(attention_output[0], axis=-1)
    weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)

    # The trunk has 5 max-pooling stages, so a 224x224 input becomes a 5x5 grid,
    # i.e. 25 attention tokens that reshape back into a square map.
    side = int(np.sqrt(weights.shape[0]))
    if side * side != weights.shape[0]:
        print("Attention tokens do not form a perfect square; truncating.")
        weights = weights[: side * side]

    attention_map = cv2.resize(weights.reshape((side, side)), img_size)

    heatmap = cv2.applyColorMap(np.uint8(255 * attention_map), cv2.COLORMAP_JET)
    original_bgr = np.uint8(img * 255)
    overlay = np.clip(heatmap * 0.4 + original_bgr * 0.6, 0, 255).astype("uint8")

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    plt.title("Original image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(attention_map, cmap="hot")
    plt.title("Attention heatmap")
    plt.axis("off")
    plt.colorbar()

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title("Attention overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    probability = float(prediction[0][0])
    print(f"Prediction: {'Real' if probability > 0.5 else 'AI-generated'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Classify a face as real or AI-generated")
    parser.add_argument("--model", default="models/cnn_baseline.keras", help="Path to the .keras model")
    parser.add_argument("--image", required=True, help="Image to classify")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--attention-map", action="store_true", help="Plot the attention map (attention model only)")
    return parser.parse_args()


def main():
    args = parse_args()

    model = tf.keras.models.load_model(args.model, custom_objects=CUSTOM_OBJECTS)
    print(f"Model loaded: {args.model}")

    img = load_and_prepare_image(args.image, (args.img_size, args.img_size))
    probability, label, confidence = predict_image(model, img)

    print("\nClassification result:")
    print(f"- Probability (P(real)): {probability:.4f}")
    print(f"- Predicted class:       {label}")
    print(f"- Confidence:            {confidence:.4f}")

    if args.attention_map:
        visualize_attention(model, img, (args.img_size, args.img_size))


if __name__ == "__main__":
    main()
