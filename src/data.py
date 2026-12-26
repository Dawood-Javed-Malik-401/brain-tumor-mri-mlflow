"""Dataset download, disk-backed PyTorch DataLoaders, and sample export."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Tuple

import numpy as np
from huggingface_hub import snapshot_download
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.model import CLASS_NAMES

HF_REPO_ID = "BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset"
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Return MRI-appropriate training and evaluation transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def _find_split_dirs(root: Path) -> Tuple[Path, Path]:
    """Locate Training and Testing directories inside the downloaded repo."""
    candidates = [root] + [p for p in root.iterdir() if p.is_dir()]
    for base in candidates:
        train_dir = base / "Training"
        test_dir = base / "Testing"
        if train_dir.is_dir() and test_dir.is_dir():
            return train_dir, test_dir
    raise FileNotFoundError(
        f"Could not find 'Training/' and 'Testing/' folders inside {root}. "
        f"Found: {[p.name for p in root.iterdir()]}"
    )


def ensure_dataset(data_dir: str | Path = "data/raw") -> Tuple[Path, Path]:
    """Download the balanced Brain Tumor MRI dataset straight to disk (no RAM bloat)."""
    data_path = Path(data_dir)
    if data_path.exists():
        try:
            return _find_split_dirs(data_path)
        except FileNotFoundError:
            pass

    data_path.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HF_REPO_ID} to {data_path} ...")
    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(data_path),
        ignore_patterns=["*.md", "*.gitattributes", "*.parquet"],
    )
    return _find_split_dirs(data_path)


def create_dataloaders(
    data_dir: str | Path = "data/raw",
    batch_size: int = 32,
    val_ratio: float = 0.15,
    num_workers: int = 2,
    seed: int = 42,
    smoke_test: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Create disk-backed stratified train/val/test DataLoaders."""
    train_dir, test_dir = ensure_dataset(data_dir)
    train_tf, eval_tf = get_transforms()

    full_train_aug = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    full_train_eval = datasets.ImageFolder(root=str(train_dir), transform=eval_tf)
    test_dataset = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    if full_train_aug.classes != CLASS_NAMES:
        raise ValueError(
            f"Unexpected class folders: {full_train_aug.classes}. Expected: {CLASS_NAMES}"
        )

    targets = np.array(full_train_aug.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))

    if smoke_test:
        # Subsample evenly for rapid local CPU sanity checks
        rng = np.random.default_rng(seed)
        train_idx = rng.choice(train_idx, size=min(128, len(train_idx)), replace=False)
        val_idx = rng.choice(val_idx, size=min(64, len(val_idx)), replace=False)
        test_indices = rng.choice(
            np.arange(len(test_dataset)), size=min(64, len(test_dataset)), replace=False
        )
        test_dataset = Subset(test_dataset, test_indices.tolist())

    train_subset = Subset(full_train_aug, train_idx.tolist())
    val_subset = Subset(full_train_eval, val_idx.tolist())

    pin = num_workers > 0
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
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader, list(full_train_aug.classes)


def export_sample_images(
    data_dir: str | Path = "data/raw",
    out_dir: str | Path = "web/samples",
) -> None:
    """Copy one real held-out test MRI per class into web/samples/ for instant UI demos."""
    _, test_dir = ensure_dataset(data_dir)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    for cls_name in CLASS_NAMES:
        cls_folder = test_dir / cls_name
        images = sorted(
            [p for p in cls_folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        if images:
            shutil.copy2(images[0], dest / f"{cls_name}.jpg")
