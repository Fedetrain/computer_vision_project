"""Train the real-vs-AI face classifier.

Two architectures share this entry point, selected with `--attention`:
  * baseline  : 5 conv blocks -> dense head
  * attention : same trunk with a hand-written self-attention layer before the head

Usage:
    python train_cnn.py --cache data/dataset_224.pkl --output models/cnn_baseline.keras
    python train_cnn.py --cache data/dataset_224.pkl --attention --output models/cnn_attention.keras
"""

import argparse

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from dataset import load_cache
from model import build_model


def train(model, X_train, y_train, X_val, y_val, epochs, batch_size, patience):
    """Fit with early stopping on val_loss and restore the best epoch's weights."""
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        verbose=1,
        restore_best_weights=True,
    )

    return model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1,
    )


def plot_history(history, show=True):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train accuracy")
    plt.plot(history.history["val_accuracy"], label="Val accuracy")
    plt.title("Model accuracy")
    plt.ylabel("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Val loss")
    plt.title("Model loss")
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.legend()

    plt.tight_layout()
    if show:
        plt.show()


def evaluate(model, X_test, y_test, show=True):
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print(f"Test loss:     {test_loss:.4f}")

    # The sigmoid output is a probability: threshold it at 0.5.
    y_pred = model.predict(X_test)
    y_pred_classes = (y_pred > 0.5).astype("int32")

    print(classification_report(y_test, y_pred_classes, target_names=["AI-generated", "Real"]))

    cm = confusion_matrix(y_test, y_pred_classes)
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    if show:
        plt.show()

    return test_acc


def parse_args():
    parser = argparse.ArgumentParser(description="Train the real-vs-AI face CNN")
    parser.add_argument("--cache", default="data/dataset_224.pkl", help="Pickle produced by dataset.py")
    parser.add_argument("--output", default="models/cnn_baseline.keras", help="Where to save the trained model")
    parser.add_argument("--attention", action="store_true", help="Insert the self-attention layer before the dense head")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--no-plots", action="store_true", help="Do not open matplotlib windows")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading dataset cache: {args.cache}")
    data = load_cache(args.cache)

    model = build_model(
        input_shape=(args.img_size, args.img_size, 3),
        use_attention=args.attention,
    )

    # Binary cross-entropy: the task is a two-class problem.
    model.compile(
        optimizer=Adam(learning_rate=args.lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history = train(
        model,
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
    )

    plot_history(history, show=not args.no_plots)
    evaluate(model, data["X_test"], data["y_test"], show=not args.no_plots)

    model.save(args.output)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
