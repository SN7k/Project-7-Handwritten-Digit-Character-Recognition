"""Model evaluation, confusion matrix generation, and error gallery visualization."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import (
    CHAR_MODEL_PATH,
    DIGIT_MODEL_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    RAW_DATA_DIR,
    ensure_project_dirs,
)
from src.dataset import get_dataloaders
from src.model import load_checkpoint


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    dataset_name: str,
    output_path: Path,
) -> None:
    """Render normalized confusion matrix heatmap for report and Streamlit viewer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float64) / row_sums

    n = len(class_names)
    figsize = (8, 6.5) if n <= 12 else (16, 13)
    annot = n <= 15

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt=".2f" if annot else "",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_title(f"{dataset_name.upper()} — Normalized Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_misclassified_gallery(
    images: List[np.ndarray],
    true_labels: List[str],
    pred_labels: List[str],
    dataset_name: str,
    output_path: Path,
    max_items: int = 20,
) -> None:
    """Save a grid of misclassified test samples for qualitative error analysis."""
    if not images:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = min(len(images), max_items)
    cols = 5
    rows = int(np.ceil(count / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes_flat = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes_flat):
        ax.axis("off")
        if i < count:
            ax.imshow(images[i], cmap="gray")
            ax.set_title(f"T:{true_labels[i]} | P:{pred_labels[i]}", fontsize=10, color="crimson")

    fig.suptitle(f"{dataset_name.upper()} — Sample Misclassifications", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def evaluate_model(
    checkpoint_path: Path,
    dataset_name: str,
    test_loader: Optional[torch.utils.data.DataLoader] = None,
    device: Optional[str] = None,
) -> Dict:
    """Evaluate a saved checkpoint on the test split and write metrics + plots."""
    ensure_project_dirs()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, _ = load_checkpoint(checkpoint_path, device=dev)

    if test_loader is None:
        _, _, test_loader, _ = get_dataloaders(
            dataset_name=dataset_name,
            data_dir=RAW_DATA_DIR,
            batch_size=256,
            num_workers=0,
        )

    y_true: List[int] = []
    y_pred: List[int] = []
    err_images: List[np.ndarray] = []
    err_true: List[str] = []
    err_pred: List[str] = []

    model.eval()
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(dev)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            t_np = targets.numpy()

            y_true.extend(t_np.tolist())
            y_pred.extend(preds.tolist())

            if len(err_images) < 20:
                imgs_np = ((images.cpu().numpy() * 0.5) + 0.5).clip(0, 1)
                for idx in range(len(t_np)):
                    if preds[idx] != t_np[idx] and len(err_images) < 20:
                        err_images.append(imgs_np[idx, 0])
                        err_true.append(class_names[int(t_np[idx])])
                        err_pred.append(class_names[int(preds[idx])])

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    labels_idx = list(range(len(class_names)))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    plot_confusion_matrix(
        cm,
        class_names=class_names,
        dataset_name=dataset_name,
        output_path=FIGURES_DIR / f"{dataset_name}_confusion_matrix.png",
    )
    plot_misclassified_gallery(
        err_images,
        true_labels=err_true,
        pred_labels=err_pred,
        dataset_name=dataset_name,
        output_path=FIGURES_DIR / f"{dataset_name}_errors.png",
    )

    summary = {
        "dataset": dataset_name,
        "checkpoint": str(checkpoint_path),
        "num_samples": len(y_true),
        "test_accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classification_report": report_dict,
    }
    metrics_path = METRICS_DIR / f"{dataset_name}_eval.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    """CLI entrypoint for evaluating a saved checkpoint."""
    parser = argparse.ArgumentParser(description="Evaluate trained handwriting CNN.")
    parser.add_argument("--dataset", choices=["mnist", "emnist_balanced"], default="mnist")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    ckpt = args.checkpoint or (DIGIT_MODEL_PATH if args.dataset == "mnist" else CHAR_MODEL_PATH)
    summary = evaluate_model(checkpoint_path=ckpt, dataset_name=args.dataset)
    print(
        f"{args.dataset} | Accuracy={summary['test_accuracy']*100:.2f}% | "
        f"Macro F1={summary['macro_f1']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
