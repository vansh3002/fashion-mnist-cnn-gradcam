"""Evaluate a trained model: confusion matrix, per-class metrics, and
Grad-CAM visualizations for the most-confused class pairs.

Run after train.py has produced results/model.pt:
    python src/evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from data import CLASS_NAMES, get_dataloaders
from gradcam import GradCAM
from model import SimpleCNN

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
MODEL_PATH = RESULTS_DIR / "model.pt"


def load_model() -> SimpleCNN:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found — run `python src/train.py` first to produce a trained model."
        )
    model = SimpleCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


def plot_training_curves() -> None:
    history_path = METRICS_DIR / "training_history.json"
    with open(history_path, "r", encoding="utf-8") as fh:
        history = json.load(fh)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["val_acc"], label="val accuracy", color="green")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Validation accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def evaluate_and_plot_confusion_matrix(model: SimpleCNN) -> np.ndarray:
    _, _, test_loader = get_dataloaders()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images).argmax(dim=1)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, output_dict=True)

    with open(METRICS_DIR / "classification_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix — Fashion-MNIST test set")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return cm


def most_confused_pairs(cm: np.ndarray, top_n: int = 3) -> list[tuple[int, int, int]]:
    """Return (true_class, predicted_class, count) for the top_n largest
    off-diagonal confusion-matrix cells — the specific misclassifications
    worth a Grad-CAM look, not every cell."""
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    flat_indices = np.argsort(off_diag, axis=None)[::-1][:top_n]
    pairs = []
    for idx in flat_indices:
        i, j = np.unravel_index(idx, off_diag.shape)
        pairs.append((int(i), int(j), int(off_diag[i, j])))
    return pairs


def gradcam_for_confused_pairs(model: SimpleCNN, cm: np.ndarray) -> None:
    """For each top-confused (true, predicted) pair, find one real test
    image with that true/predicted combination and save its Grad-CAM
    heatmap overlaid on the original image."""
    _, _, test_loader = get_dataloaders(batch_size=1)
    pairs = most_confused_pairs(cm)
    remaining = {pair[:2]: pair for pair in pairs}

    cam = GradCAM(model, model.feature_layer)
    found = 0
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4))
    if len(pairs) == 1:
        axes = [axes]

    for image, label in test_loader:
        if found == len(pairs):
            break
        with torch.no_grad():
            pred = model(image).argmax(dim=1).item()
        key = (label.item(), pred)
        if key in remaining:
            heatmap = cam.generate(image, target_class=pred)
            img_np = image.squeeze().numpy()

            ax = axes[found]
            ax.imshow(img_np, cmap="gray")
            ax.imshow(heatmap.detach().numpy(), cmap="jet", alpha=0.5)
            ax.set_title(f"True: {CLASS_NAMES[key[0]]}\nPred: {CLASS_NAMES[key[1]]}", fontsize=10)
            ax.axis("off")

            del remaining[key]
            found += 1

    cam.close()
    fig.suptitle("Grad-CAM on the most frequently confused class pairs")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gradcam_confused_pairs.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model()
    plot_training_curves()
    cm = evaluate_and_plot_confusion_matrix(model)
    np.save(METRICS_DIR / "confusion_matrix.npy", cm)
    gradcam_for_confused_pairs(model, cm)
    print("Evaluation complete. Figures in results/figures/, metrics in results/metrics/.")
    print("Most confused pairs (true -> predicted, count):")
    for true_idx, pred_idx, count in most_confused_pairs(cm):
        print(f"  {CLASS_NAMES[true_idx]} -> {CLASS_NAMES[pred_idx]}: {count}")


if __name__ == "__main__":
    main()
