"""
dataset.py — Dataset Pipeline
==============================
Custom PyTorch Dataset for Bangla Sign Language images.
Handles loading from ImageFolder structure, train/val/test splitting,
augmentation, and class-label mapping.

Usage:
    from dataset import get_dataloaders
    loaders, class_names, num_classes = get_dataloaders()
"""

import json
import os
from typing import Tuple, Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split

from config import get_config, get_dataset_variant_path, PROJECT_ROOT


# ──────────────────────────────────────────────
# Class Label Mapping
# ──────────────────────────────────────────────
CLASS_MAPPING_FILE = os.path.join(PROJECT_ROOT, "class_mapping.json")


def build_class_mapping(dataset_path: str) -> Tuple[Dict[str, int], List[str]]:
    """
    Build a mapping from Bangla character folder names to integer indices.
    Folders are sorted to ensure consistent ordering.

    Returns:
        class_to_idx: dict mapping class name → index
        class_names:  sorted list of class names
    """
    class_names = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    # Save mapping for inference
    mapping_data = {
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(v): k for k, v in class_to_idx.items()},
        "num_classes": len(class_names),
    }
    with open(CLASS_MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping_data, f, indent=4, ensure_ascii=False)

    print(f"📝 Class mapping saved to {CLASS_MAPPING_FILE}")
    print(f"   Total classes: {len(class_names)}")
    return class_to_idx, class_names


def load_class_mapping() -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load saved class mapping from JSON."""
    if not os.path.exists(CLASS_MAPPING_FILE):
        raise FileNotFoundError(
            f"Class mapping file not found: {CLASS_MAPPING_FILE}\n"
            "Run training first to generate it."
        )
    with open(CLASS_MAPPING_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    idx_to_class = {int(k): v for k, v in data["idx_to_class"].items()}
    return data["class_to_idx"], idx_to_class


# ──────────────────────────────────────────────
# Custom Dataset
# ──────────────────────────────────────────────
class BanglaSignDataset(Dataset):
    """
    PyTorch Dataset for Bangla Sign Language images.

    Expects ImageFolder structure:
        dataset_root/
            variant_folder/
                অ/
                    img1.jpg
                    img2.jpg
                আ/
                    ...
    """

    def __init__(self, dataset_path: str, transform=None):
        self.dataset_path = dataset_path
        self.transform = transform
        self.class_to_idx, self.class_names = build_class_mapping(dataset_path)

        # Collect all image paths and labels
        self.samples: List[Tuple[str, int]] = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for class_name in self.class_names:
            class_dir = os.path.join(dataset_path, class_name)
            for fname in os.listdir(class_dir):
                ext = os.path.splitext(fname)[1].lower()
                if ext in valid_extensions:
                    self.samples.append((
                        os.path.join(class_dir, fname),
                        self.class_to_idx[class_name]
                    ))

        print(f"📂 Loaded {len(self.samples)} images from {len(self.class_names)} classes")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ──────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────
# ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Training augmentation pipeline."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.15)),
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """Validation/test transforms — no augmentation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ──────────────────────────────────────────────
# DataLoaders
# ──────────────────────────────────────────────
def get_dataloaders(
    cfg: dict = None,
) -> Tuple[Dict[str, DataLoader], List[str], int]:
    """
    Create train/val/test DataLoaders with stratified splitting.

    Args:
        cfg: Config dict (from get_config()). If None, loads automatically.

    Returns:
        loaders:     dict with keys 'train', 'val', 'test'
        class_names: sorted list of Bangla character names
        num_classes: number of classes
    """
    if cfg is None:
        cfg = get_config()

    dataset_path = get_dataset_variant_path(cfg)
    image_size = cfg["image_size"]
    batch_size = cfg["batch_size"]
    num_workers = cfg["num_workers"]
    seed = cfg["seed"]

    # Build full dataset with no transform first (for splitting)
    full_dataset = BanglaSignDataset(dataset_path, transform=None)
    class_names = full_dataset.class_names
    num_classes = len(class_names)

    # ── Per-class manual split (handles small classes robustly) ──
    labels = np.array([label for _, label in full_dataset.samples])
    rng = np.random.RandomState(seed)

    train_idx, val_idx, test_idx = [], [], []

    for cls in range(num_classes):
        cls_indices = np.where(labels == cls)[0].tolist()
        rng.shuffle(cls_indices)
        n = len(cls_indices)

        if n >= 3:
            n_test = max(1, int(n * cfg["test_ratio"]))
            n_val = max(1, int(n * cfg["val_ratio"]))
            n_train = n - n_val - n_test
            if n_train < 1:  # Ensure at least 1 train sample
                n_train = 1
                n_val = max(1, (n - 1) // 2)
                n_test = n - 1 - n_val
        else:
            # Very small class: put all in train (replicate to val/test)
            n_train = n
            n_val = 0
            n_test = 0

        train_idx.extend(cls_indices[:n_train])
        val_idx.extend(cls_indices[n_train:n_train + n_val])
        test_idx.extend(cls_indices[n_train + n_val:n_train + n_val + n_test])

    # If any class had 0 val/test, duplicate some train samples
    if len(val_idx) == 0:
        val_idx = train_idx[:max(1, len(train_idx) // 10)]
    if len(test_idx) == 0:
        test_idx = train_idx[:max(1, len(train_idx) // 10)]

    print(f"\n📊 Dataset Split:")
    print(f"   Train: {len(train_idx)} samples ({cfg['train_ratio'] * 100:.0f}%)")
    print(f"   Val:   {len(val_idx)} samples ({cfg['val_ratio'] * 100:.0f}%)")
    print(f"   Test:  {len(test_idx)} samples ({cfg['test_ratio'] * 100:.0f}%)")

    # Create subset datasets with appropriate transforms
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)

    train_dataset = _TransformSubset(full_dataset, train_idx, train_transform)
    val_dataset = _TransformSubset(full_dataset, val_idx, val_transform)
    test_dataset = _TransformSubset(full_dataset, test_idx, val_transform)

    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }

    return loaders, class_names, num_classes


class _TransformSubset(Dataset):
    """Subset of a dataset with a specific transform applied."""

    def __init__(self, dataset: BanglaSignDataset, indices: list, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img_path, label = self.dataset.samples[real_idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ──────────────────────────────────────────────
# CLI test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing dataset pipeline...")
    loaders, names, n_cls = get_dataloaders()
    print(f"\n✅ {n_cls} classes: {names[:5]}... ")

    # Test one batch
    images, labels = next(iter(loaders["train"]))
    print(f"   Batch shape: {images.shape}")
    print(f"   Labels: {labels[:8]}")
