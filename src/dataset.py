"""Dataset loaders for MNIST and EMNIST Balanced with orientation fix and augmentations."""

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import DIGIT_LABELS, EMNIST_BALANCED_LABELS, RAW_DATA_DIR


def fix_emnist_orientation(img: Image.Image) -> Image.Image:
    """Transpose EMNIST raw coordinates back to upright human-readable orientation."""
    transpose_op = getattr(Image, "Transpose", Image).TRANSPOSE
    return img.transpose(transpose_op)


class RandomStrokeMorphology:
    """Domain-adaptation transform simulating thin ballpoint vs thick marker strokes."""

    def __init__(self, p: float = 0.40) -> None:
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        mode = random.random()
        if mode < 0.55:
            # Soft erosion (thinner ballpoint pen strokes like scanned paper forms)
            thin = img.filter(ImageFilter.MinFilter(3))
            alpha = random.uniform(0.40, 0.80)
            arr = (1.0 - alpha) * np.asarray(img, dtype=np.float32) + alpha * np.asarray(thin, dtype=np.float32)
            return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode=img.mode)
        # Soft dilation (ink bleed / bold pen strokes)
        bold = img.filter(ImageFilter.MaxFilter(3))
        alpha = random.uniform(0.30, 0.65)
        arr = (1.0 - alpha) * np.asarray(img, dtype=np.float32) + alpha * np.asarray(bold, dtype=np.float32)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode=img.mode)


def build_transforms(dataset_name: str, augment: bool) -> transforms.Compose:
    """Build normalized PyTorch image transforms for training or evaluation."""
    steps = []
    if dataset_name == "emnist_balanced":
        steps.append(transforms.Lambda(fix_emnist_orientation))

    if augment:
        steps.extend(
            [
                RandomStrokeMorphology(p=0.40),
                transforms.RandomAffine(
                    degrees=12,
                    translate=(0.08, 0.08),
                    scale=(0.82, 1.14),
                    shear=7,
                    fill=0,
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.65))],
                    p=0.20,
                ),
            ]
        )

    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    return transforms.Compose(steps)


def get_class_names(dataset_name: str) -> List[str]:
    """Return ordered human-readable class labels for the given dataset key."""
    if dataset_name == "mnist":
        return list(DIGIT_LABELS)
    if dataset_name == "emnist_balanced":
        return list(EMNIST_BALANCED_LABELS)
    raise ValueError(f"Unsupported dataset: {dataset_name!r}")


def _load_tv_dataset(
    dataset_name: str,
    root: Path,
    train: bool,
    transform: transforms.Compose,
    download: bool = True,
):
    """Instantiate torchvision MNIST or EMNIST Balanced split."""
    if dataset_name == "mnist":
        return datasets.MNIST(root=str(root), train=train, transform=transform, download=download)
    if dataset_name == "emnist_balanced":
        return datasets.EMNIST(
            root=str(root),
            split="balanced",
            train=train,
            transform=transform,
            download=download,
        )
    raise ValueError(f"Unsupported dataset: {dataset_name!r}")


def get_dataloaders(
    dataset_name: str,
    data_dir: Path = RAW_DATA_DIR,
    batch_size: int = 128,
    val_split: float = 0.10,
    num_workers: int = 2,
    seed: int = 42,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Create train, validation (unaugmented), and test DataLoaders with class names."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_tf = build_transforms(dataset_name, augment=True)
    eval_tf = build_transforms(dataset_name, augment=False)

    full_train_aug = _load_tv_dataset(dataset_name, data_dir, train=True, transform=train_tf, download=download)
    full_train_eval = _load_tv_dataset(dataset_name, data_dir, train=True, transform=eval_tf, download=download)
    test_ds = _load_tv_dataset(dataset_name, data_dir, train=False, transform=eval_tf, download=download)

    total = len(full_train_aug)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=generator).tolist()

    if max_train_samples is not None and max_train_samples < total:
        perm = perm[:max_train_samples]

    n_val = max(1, int(len(perm) * val_split))
    val_indices = perm[:n_val]
    train_indices = perm[n_val:]

    train_subset = Subset(full_train_aug, train_indices)
    val_subset = Subset(full_train_eval, val_indices)

    if max_test_samples is not None and max_test_samples < len(test_ds):
        test_ds = Subset(test_ds, list(range(max_test_samples)))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    class_names = get_class_names(dataset_name)
    return train_loader, val_loader, test_loader, class_names
