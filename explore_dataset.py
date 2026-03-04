"""
explore_dataset.py — Dataset Explorer & Visualizer
====================================================
Analyzes the dataset: image counts, class distribution,
sample visualization, and corruption checks.

Usage:
    python explore_dataset.py
    python explore_dataset.py --variant clean
"""

import os
import argparse
from collections import Counter

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from PIL import Image

from config import get_config, get_dataset_variant_path, DATASET_VARIANTS, RESULTS_DIR

# Use a font that supports Bangla characters if available
matplotlib.rcParams['font.family'] = 'sans-serif'


def count_images(dataset_path: str) -> dict:
    """Count images per class and total."""
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_counts = {}
    corrupted = []

    classes = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])

    for class_name in classes:
        class_dir = os.path.join(dataset_path, class_name)
        count = 0
        for fname in os.listdir(class_dir):
            ext = os.path.splitext(fname)[1].lower()
            if ext in valid_extensions:
                # Quick corruption check
                try:
                    img_path = os.path.join(class_dir, fname)
                    with Image.open(img_path) as img:
                        img.verify()
                    count += 1
                except Exception as e:
                    corrupted.append((os.path.join(class_dir, fname), str(e)))
        class_counts[class_name] = count

    return class_counts, corrupted


def plot_class_distribution(class_counts: dict, variant_name: str, save_path: str = None):
    """Plot bar chart of images per class."""
    names = list(class_counts.keys())
    counts = list(class_counts.values())

    fig, ax = plt.subplots(figsize=(max(16, len(names) * 0.5), 6))

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(names)))
    bars = ax.bar(range(len(names)), counts, color=colors, edgecolor='white', linewidth=0.5)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_xlabel("Class (Bangla Character)", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.set_title(f"Class Distribution — {variant_name}", fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.5,
                str(count), ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Distribution plot saved to {save_path}")
    plt.show()


def show_sample_images(dataset_path: str, num_per_class: int = 2, max_classes: int = 20):
    """Display sample images from each class in a grid."""
    classes = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])[:max_classes]

    fig, axes = plt.subplots(len(classes), num_per_class,
                             figsize=(num_per_class * 2.5, len(classes) * 2.5))

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for i, class_name in enumerate(classes):
        class_dir = os.path.join(dataset_path, class_name)
        images = [f for f in os.listdir(class_dir)
                  if os.path.splitext(f)[1].lower() in valid_extensions][:num_per_class]

        for j in range(num_per_class):
            ax = axes[i, j] if len(classes) > 1 else axes[j]
            if j < len(images):
                img = Image.open(os.path.join(class_dir, images[j]))
                ax.imshow(img)
                if j == 0:
                    ax.set_ylabel(class_name, fontsize=10, rotation=0,
                                  labelpad=30, va='center')
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Sample Images per Class", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.show()


def print_dataset_summary(class_counts: dict, corrupted: list, variant_name: str):
    """Print a formatted summary of the dataset."""
    total = sum(class_counts.values())
    counts = list(class_counts.values())

    print("\n" + "=" * 60)
    print(f"  📊 DATASET SUMMARY — {variant_name}")
    print("=" * 60)
    print(f"  Total classes:  {len(class_counts)}")
    print(f"  Total images:   {total}")
    print(f"  Min per class:  {min(counts)}")
    print(f"  Max per class:  {max(counts)}")
    print(f"  Mean per class: {np.mean(counts):.1f}")
    print(f"  Std per class:  {np.std(counts):.1f}")
    print(f"  Corrupted:      {len(corrupted)}")

    if corrupted:
        print("\n  ⚠️  Corrupted images:")
        for path, err in corrupted[:10]:
            print(f"      {path}: {err}")

    print("\n  Per-class breakdown:")
    print("  " + "-" * 40)
    for name, count in class_counts.items():
        bar = "█" * (count // 5) if count < 200 else "█" * 40
        print(f"  {name:>4s}: {count:>4d} {bar}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Explore Bangla Sign Language Dataset")
    parser.add_argument("--variant", type=str, default=None,
                        choices=list(DATASET_VARIANTS.keys()),
                        help="Dataset variant to explore")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip showing plots")
    args = parser.parse_args()

    cfg = get_config()
    if args.variant:
        cfg["dataset_variant"] = args.variant

    variant_name = cfg["dataset_variant"]
    dataset_path = get_dataset_variant_path(cfg)

    print(f"\n🔍 Exploring dataset: {dataset_path}")
    print("   This may take a moment (checking for corrupted images)...\n")

    class_counts, corrupted = count_images(dataset_path)
    print_dataset_summary(class_counts, corrupted, variant_name)

    if not args.no_plot:
        save_path = os.path.join(RESULTS_DIR, f"class_distribution_{variant_name}.png")
        plot_class_distribution(class_counts, variant_name, save_path=save_path)
        show_sample_images(dataset_path, num_per_class=2, max_classes=15)


if __name__ == "__main__":
    main()
