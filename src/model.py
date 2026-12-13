"""PyTorch CNN model definition and checkpoint serialization helpers."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double 3x3 convolutional block with BatchNorm, ReLU, MaxPool, and spatial dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout2d: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout2d) if dropout2d > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class HandwritingCNN(nn.Module):
    """Compact high-accuracy CNN for 28x28 grayscale digit and character classification."""

    def __init__(self, num_classes: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        self.features = nn.Sequential(
            ConvBlock(1, 32, dropout2d=0.05),   # 28x28 -> 14x14
            ConvBlock(32, 64, dropout2d=0.10),  # 14x14 -> 7x7
            ConvBlock(64, 128, dropout2d=0.15), # 7x7 -> 3x3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout),
            nn.Linear(256, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def _to_builtin(value: Any) -> Any:
    """Recursively convert numpy/tensor scalars into plain Python types for safe checkpoints."""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def save_checkpoint(
    model: HandwritingCNN,
    path: Path,
    class_names: List[str],
    dataset_name: str,
    metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model weights and metadata safely to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "dropout": model.dropout,
        "class_names": list(class_names),
        "dataset_name": str(dataset_name),
        "metrics": _to_builtin(metrics or {}),
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    device: str = "cpu",
) -> Tuple[HandwritingCNN, List[str], Dict[str, Any]]:
    """Restore a saved HandwritingCNN checkpoint onto the requested device."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    num_classes = int(checkpoint["num_classes"])
    dropout = float(checkpoint.get("dropout", 0.25))
    class_names = list(checkpoint["class_names"])

    model = HandwritingCNN(num_classes=num_classes, dropout=dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, dict(checkpoint.get("metrics", {}))
