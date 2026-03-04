"""
utils.py — Utility Functions
=============================
Common helpers used across the project: metrics tracking,
early stopping, visualization, and reproducibility.
"""

import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"🌱 Random seed set to {seed}")


class AverageMeter:
    """
    Computes and stores the running average and current value.

    Usage:
        meter = AverageMeter("Loss")
        for batch in loader:
            loss = compute_loss(...)
            meter.update(loss.item(), batch_size)
        print(meter)
    """

    def __init__(self, name: str = "Metric"):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


class EarlyStopping:
    """
    Early stopping to halt training when validation loss stops improving.

    Args:
        patience: Number of epochs to wait after last improvement.
        min_delta: Minimum change to qualify as an improvement.
        mode: 'min' for loss, 'max' for accuracy.
    """

    def __init__(self, patience: int = 7, min_delta: float = 0.0, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, current_score: float) -> bool:
        if self.best_score is None:
            self.best_score = current_score
            return False

        if self.mode == "min":
            improved = current_score < self.best_score - self.min_delta
        else:
            improved = current_score > self.best_score + self.min_delta

        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"\n⛔ Early stopping triggered after {self.patience} epochs without improvement.")
                return True
            print(f"   ⏳ EarlyStopping counter: {self.counter}/{self.patience}")

        return False


def plot_training_curves(history: dict, save_path: str = None):
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history: Dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
        save_path: If provided, saves the figure to this path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2, color="#FF6B6B")
    axes[0].plot(history["val_loss"], label="Val Loss", linewidth=2, color="#4ECDC4")
    axes[0].set_title("Loss Curves", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history["train_acc"], label="Train Accuracy", linewidth=2, color="#FF6B6B")
    axes[1].plot(history["val_acc"], label="Val Accuracy", linewidth=2, color="#4ECDC4")
    axes[1].set_title("Accuracy Curves", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 Training curves saved to {save_path}")
    plt.show()


def get_device() -> torch.device:
    """Auto-detect the best available device (CUDA > CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"🚀 Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("💻 Using CPU (training will be slower)")
    return device


def count_parameters(model: torch.nn.Module) -> dict:
    """Count total and trainable parameters in a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    info = {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "total_millions": total / 1e6,
        "trainable_millions": trainable / 1e6,
    }
    print(f"📐 Parameters — Total: {info['total_millions']:.2f}M | "
          f"Trainable: {info['trainable_millions']:.2f}M | "
          f"Frozen: {frozen / 1e6:.2f}M")
    return info
