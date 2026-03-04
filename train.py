"""
train.py — Training Pipeline
==============================
Two-stage training with ConvNeXt V2:
  Stage 1: Frozen backbone, train classifier head (high LR)
  Stage 2: Full fine-tuning (low LR)

Features: AMP, early stopping, checkpointing, TensorBoard logging.

Usage:
    python train.py
    python train.py --epochs 50 --batch-size 16 --variant plan
    python train.py --resume checkpoints/best_model.pth
"""

import argparse
import os
import time
import json

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import get_config, CHECKPOINT_DIR, LOG_DIR, RESULTS_DIR
from dataset import get_dataloaders
from model import get_model
from utils import (
    set_seed, AverageMeter, EarlyStopping,
    plot_training_curves, get_device, count_parameters,
)


def train_one_epoch(
    model, loader, criterion, optimizer, scaler, device, use_amp
) -> tuple:
    """Train for one epoch. Returns (avg_loss, accuracy)."""
    model.train()
    loss_meter = AverageMeter("Loss")
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Train", leave=False, ncols=100)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        if use_amp and device.type == "cuda":
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        loss_meter.update(loss.item(), images.size(0))
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{100. * correct / total:.1f}%")

    accuracy = 100.0 * correct / total
    return loss_meter.avg, accuracy


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp) -> tuple:
    """Validate model. Returns (avg_loss, accuracy)."""
    model.eval()
    loss_meter = AverageMeter("Loss")
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Val  ", leave=False, ncols=100)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        if use_amp and device.type == "cuda":
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        loss_meter.update(loss.item(), images.size(0))
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total
    return loss_meter.avg, accuracy


def train(cfg: dict):
    """Full two-stage training pipeline."""
    # ─── Setup ────────────────────────────────
    set_seed(cfg["seed"])
    device = get_device()
    use_amp = cfg["mixed_precision"] and device.type == "cuda"

    print("\n" + "=" * 60)
    print("  🏋️  BANGLA SIGN LANGUAGE — TRAINING")
    print("=" * 60)

    # ─── Data ─────────────────────────────────
    loaders, class_names, num_classes = get_dataloaders(cfg)

    # ─── Model ────────────────────────────────
    model = get_model(num_classes=num_classes, pretrained=cfg["pretrained"])
    model = model.to(device)
    count_parameters(model)

    # ─── Loss & AMP ───────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler() if use_amp else None

    # ─── TensorBoard ──────────────────────────
    run_name = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(os.path.join(LOG_DIR, run_name))
    print(f"📝 TensorBoard logs: {os.path.join(LOG_DIR, run_name)}")

    # ─── History ──────────────────────────────
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    global_epoch = 0

    # ═══════════════════════════════════════════
    # STAGE 1: Frozen backbone
    # ═══════════════════════════════════════════
    print("\n" + "─" * 60)
    print("  📌 STAGE 1: Training classifier head (backbone frozen)")
    print("─" * 60)

    model.freeze_backbone()
    count_parameters(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr_stage1"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2
    )
    early_stop = EarlyStopping(patience=cfg["early_stopping_patience"], mode="max")

    for epoch in range(cfg["epochs_stage1"]):
        global_epoch += 1
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n📅 Epoch {global_epoch} (Stage 1 — {epoch + 1}/{cfg['epochs_stage1']})  LR={current_lr:.6f}")

        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, use_amp
        )
        val_loss, val_acc = validate(
            model, loaders["val"], criterion, device, use_amp
        )
        scheduler.step()

        # Log
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, global_epoch)
        writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, global_epoch)
        writer.add_scalar("LR", current_lr, global_epoch)

        print(f"   Train — Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"   Val   — Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%")

        # Checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "epoch": global_epoch,
                "stage": 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_names": class_names,
                "num_classes": num_classes,
                "config": cfg,
            }
            torch.save(checkpoint, os.path.join(CHECKPOINT_DIR, "best_model.pth"))
            print(f"   💾 Best model saved (Val Acc: {val_acc:.2f}%)")

        if early_stop(val_acc):
            break

    # ═══════════════════════════════════════════
    # STAGE 2: Full fine-tuning
    # ═══════════════════════════════════════════
    print("\n" + "─" * 60)
    print("  📌 STAGE 2: Full fine-tuning (backbone unfrozen)")
    print("─" * 60)

    model.unfreeze_backbone()
    count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.get_optimizer_param_groups(
            lr_backbone=cfg["lr_stage2"] * 0.1,   # Lower LR for backbone
            lr_head=cfg["lr_stage2"],
        ),
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    early_stop = EarlyStopping(patience=cfg["early_stopping_patience"], mode="max")

    for epoch in range(cfg["epochs_stage2"]):
        global_epoch += 1
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n📅 Epoch {global_epoch} (Stage 2 — {epoch + 1}/{cfg['epochs_stage2']})  LR={current_lr:.6f}")

        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, use_amp
        )
        val_loss, val_acc = validate(
            model, loaders["val"], criterion, device, use_amp
        )
        scheduler.step()

        # Log
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, global_epoch)
        writer.add_scalars("Accuracy", {"train": train_acc, "val": val_acc}, global_epoch)
        writer.add_scalar("LR", current_lr, global_epoch)

        print(f"   Train — Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"   Val   — Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%")

        # Checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "epoch": global_epoch,
                "stage": 2,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_names": class_names,
                "num_classes": num_classes,
                "config": cfg,
            }
            torch.save(checkpoint, os.path.join(CHECKPOINT_DIR, "best_model.pth"))
            print(f"   💾 Best model saved (Val Acc: {val_acc:.2f}%)")

        if early_stop(val_acc):
            break

    # ─── Final ────────────────────────────────
    writer.close()

    # Save training history
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Plot curves
    plot_training_curves(
        history,
        save_path=os.path.join(RESULTS_DIR, "training_curves.png"),
    )

    print("\n" + "=" * 60)
    print(f"  ✅ Training complete! Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"  📁 Checkpoint: {os.path.join(CHECKPOINT_DIR, 'best_model.pth')}")
    print(f"  📊 TensorBoard: tensorboard --logdir {LOG_DIR}")
    print("=" * 60)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Bangla Sign Language Model")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override total epochs (split 20/80 between stages)")
    parser.add_argument("--epochs-s1", type=int, default=None,
                        help="Stage 1 epochs")
    parser.add_argument("--epochs-s2", type=int, default=None,
                        help="Stage 2 epochs")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None,
                        help="Override Stage 2 learning rate")
    parser.add_argument("--variant", type=str, default=None,
                        choices=["clean", "noisy", "plan", "mixed"])
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Train from scratch (no pretrained weights)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from")
    args = parser.parse_args()

    cfg = get_config()

    # Apply CLI overrides
    if args.epochs:
        cfg["epochs_stage1"] = max(1, args.epochs // 5)
        cfg["epochs_stage2"] = args.epochs - cfg["epochs_stage1"]
    if args.epochs_s1:
        cfg["epochs_stage1"] = args.epochs_s1
    if args.epochs_s2:
        cfg["epochs_stage2"] = args.epochs_s2
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.lr:
        cfg["lr_stage2"] = args.lr
    if args.variant:
        cfg["dataset_variant"] = args.variant
    if args.no_pretrained:
        cfg["pretrained"] = False

    # Print config
    print("\n📋 Training Configuration:")
    for k, v in cfg.items():
        print(f"   {k}: {v}")

    train(cfg)
