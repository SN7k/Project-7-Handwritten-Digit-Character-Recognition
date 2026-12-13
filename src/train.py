"""Training script for DigitCNN (MNIST) and CharCNN (EMNIST Balanced)."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.config import (
    CHAR_MODEL_PATH,
    CLASS_MAPPINGS_PATH,
    DEFAULT_CLASS_MAPPINGS,
    DIGIT_MODEL_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    RAW_DATA_DIR,
    ensure_project_dirs,
)
from src.dataset import get_dataloaders
from src.evaluate import evaluate_model
from src.model import HandwritingCNN, save_checkpoint


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, float]:
    """Run one training or evaluation epoch and return mean loss and accuracy."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    return {
        "loss": total_loss / max(1, total_samples),
        "acc": total_correct / max(1, total_samples),
    }


def plot_training_history(history: Dict[str, List[float]], dataset_name: str, output_path: Path) -> None:
    """Save loss and accuracy curves for project documentation and dashboard display."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{dataset_name.upper()} — Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Acc")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", label="Val Acc")
    axes[1].set_title(f"{dataset_name.upper()} — Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def update_class_mappings_file(
    dataset_name: str,
    class_names: List[str],
    output_path: Path = CLASS_MAPPINGS_PATH,
) -> None:
    """Persist dataset class label mappings alongside saved model weights."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mappings = dict(DEFAULT_CLASS_MAPPINGS)
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            mappings.update(json.load(f))
    mappings[dataset_name] = list(class_names)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(mappings, f, indent=2)


def train_model(
    dataset_name: str = "mnist",
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.25,
    num_workers: int = 2,
    data_dir: Path = RAW_DATA_DIR,
    model_path: Optional[Path] = None,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict:
    """Train HandwritingCNN, checkpoint the best validation weights, and evaluate test split."""
    ensure_project_dirs()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if model_path is None:
        model_path = DIGIT_MODEL_PATH if dataset_name == "mnist" else CHAR_MODEL_PATH

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        dataset_name=dataset_name,
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
    )

    model = HandwritingCNN(num_classes=len(class_names), dropout=dropout).to(dev)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    start_time = time.time()

    print(f"Training {dataset_name} on {dev} for {epochs} epochs ({len(class_names)} classes)...")
    for epoch in range(1, epochs + 1):
        tr = _run_epoch(model, train_loader, criterion, dev, optimizer=optimizer)
        va = _run_epoch(model, val_loader, criterion, dev, optimizer=None)
        scheduler.step()

        history["train_loss"].append(tr["loss"])
        history["train_acc"].append(tr["acc"])
        history["val_loss"].append(va["loss"])
        history["val_acc"].append(va["acc"])

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={tr['loss']:.4f} train_acc={tr['acc']*100:.2f}% | "
            f"val_loss={va['loss']:.4f} val_acc={va['acc']*100:.2f}%"
        )

        if va["acc"] > best_val_acc:
            best_val_acc = va["acc"]
            save_checkpoint(
                model=model,
                path=model_path,
                class_names=class_names,
                dataset_name=dataset_name,
                metrics={"best_val_acc": best_val_acc, "epoch": epoch},
            )

    elapsed = round(time.time() - start_time, 2)
    update_class_mappings_file(dataset_name, class_names)

    history_path = METRICS_DIR / f"{dataset_name}_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    plot_training_history(
        history,
        dataset_name=dataset_name,
        output_path=FIGURES_DIR / f"{dataset_name}_training_curves.png",
    )

    eval_summary = evaluate_model(
        checkpoint_path=model_path,
        dataset_name=dataset_name,
        test_loader=test_loader,
        device=dev,
    )
    eval_summary["training_seconds"] = elapsed
    return eval_summary


def main() -> None:
    """CLI entrypoint for training DigitCNN or CharCNN."""
    parser = argparse.ArgumentParser(description="Train handwritten recognition CNN.")
    parser.add_argument("--dataset", choices=["mnist", "emnist_balanced"], default="mnist")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    args = parser.parse_args()

    summary = train_model(
        dataset_name=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )
    print(f"Done. Test accuracy: {summary['test_accuracy']*100:.2f}%")


if __name__ == "__main__":
    main()
