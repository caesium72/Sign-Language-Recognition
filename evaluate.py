"""
evaluate.py — Model Evaluation
================================
Evaluate a trained model on the test set with:
  - Overall accuracy
  - Per-class precision, recall, F1
  - Confusion matrix heatmap
  - Classification report

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best_model.pth
"""

import argparse
import os
import json

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, f1_score
)
from tqdm import tqdm

from config import get_config, CHECKPOINT_DIR, RESULTS_DIR
from dataset import get_dataloaders, load_class_mapping
from model import get_model
from utils import get_device


def evaluate(checkpoint_path: str = None, cfg: dict = None):
    """Run full evaluation on the test set."""
    if cfg is None:
        cfg = get_config()

    device = get_device()
    use_amp = cfg["mixed_precision"] and device.type == "cuda"

    # ─── Load checkpoint ──────────────────────
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"No checkpoint found at {checkpoint_path}\n"
            "Please train the model first: python train.py"
        )

    print(f"\n📦 Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    class_names = checkpoint.get("class_names", None)
    num_classes = checkpoint.get("num_classes", 46)

    # ─── Model ────────────────────────────────
    model = get_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"   Loaded from epoch {checkpoint.get('epoch', '?')} "
          f"(Stage {checkpoint.get('stage', '?')}, "
          f"Val Acc: {checkpoint.get('val_acc', 0):.2f}%)")

    # ─── Data ─────────────────────────────────
    loaders, class_names_data, _ = get_dataloaders(cfg)
    if class_names is None:
        class_names = class_names_data

    # ─── Inference ────────────────────────────
    all_preds = []
    all_labels = []

    print("\n🔍 Evaluating on test set...")
    with torch.no_grad():
        for images, labels in tqdm(loaders["test"], desc="  Test", ncols=100):
            images = images.to(device)

            if use_amp and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    outputs = model(images)
            else:
                outputs = model(images)

            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ─── Metrics ──────────────────────────────
    overall_acc = accuracy_score(all_labels, all_preds) * 100
    macro_f1 = f1_score(all_labels, all_preds, average='macro') * 100

    print("\n" + "=" * 60)
    print("  📊 EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Overall Accuracy:  {overall_acc:.2f}%")
    print(f"  Macro F1 Score:    {macro_f1:.2f}%")
    print(f"  Total test samples: {len(all_labels)}")

    # Classification report
    target_names = class_names if class_names else [str(i) for i in range(num_classes)]
    report = classification_report(
        all_labels, all_preds,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    print("\n📋 Classification Report:")
    print(report)

    # Save report
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Overall Accuracy: {overall_acc:.2f}%\n")
        f.write(f"Macro F1 Score: {macro_f1:.2f}%\n\n")
        f.write(report)
    print(f"📄 Report saved to {report_path}")

    # ─── Confusion Matrix ─────────────────────
    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(max(16, num_classes * 0.4), max(14, num_classes * 0.35)))
    sns.heatmap(
        cm, annot=(num_classes <= 30), fmt='d',
        cmap='Blues',
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
        linewidths=0.5,
        linecolor='white',
    )
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True", fontsize=13)
    ax.set_title(f"Confusion Matrix — Accuracy: {overall_acc:.2f}%", fontsize=15, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()

    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"📊 Confusion matrix saved to {cm_path}")
    plt.show()

    # ─── Per-class accuracy bar chart ─────────
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    per_class_acc = np.nan_to_num(per_class_acc)

    fig, ax = plt.subplots(figsize=(max(16, num_classes * 0.5), 6))
    colors = ['#FF6B6B' if acc < 80 else '#4ECDC4' if acc < 95 else '#2ECC71' for acc in per_class_acc]
    bars = ax.bar(range(num_classes), per_class_acc, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(num_classes))
    ax.set_xticklabels(target_names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Per-Class Accuracy", fontsize=14, fontweight='bold')
    ax.axhline(y=overall_acc, color='gray', linestyle='--', alpha=0.7,
               label=f'Overall: {overall_acc:.1f}%')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()

    acc_path = os.path.join(RESULTS_DIR, "per_class_accuracy.png")
    plt.savefig(acc_path, dpi=150, bbox_inches='tight')
    print(f"📊 Per-class accuracy saved to {acc_path}")
    plt.show()

    # ─── Save results JSON ────────────────────
    results = {
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_accuracy": {
            name: round(float(acc), 4)
            for name, acc in zip(target_names, per_class_acc)
        },
        "total_test_samples": len(all_labels),
        "num_classes": num_classes,
    }
    results_json_path = os.path.join(RESULTS_DIR, "evaluation_results.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"📄 Results JSON saved to {results_json_path}")

    print("\n" + "=" * 60)
    print(f"  ✅ Evaluation complete! Overall Accuracy: {overall_acc:.2f}%")
    print("=" * 60)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Bangla Sign Language Model")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--variant", type=str, default=None,
                        choices=["clean", "noisy", "plan", "mixed"])
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = get_config()
    if args.variant:
        cfg["dataset_variant"] = args.variant
    if args.batch_size:
        cfg["batch_size"] = args.batch_size

    evaluate(checkpoint_path=args.checkpoint, cfg=cfg)
