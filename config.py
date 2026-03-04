"""
config.py — Persistent Configuration Manager
=============================================
Stores dataset path and hyperparameters so the user only needs to
set the dataset location once. All settings are saved to
`dataset_config.json` in the project root.

Usage:
    from config import get_config, get_dataset_path, set_dataset_path

    # First run: prompts user for path, saves it
    # Subsequent runs: loads automatically from JSON
    dataset_root = get_dataset_path()
"""

import json
import os
import sys

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(PROJECT_ROOT, "dataset_config.json")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Ensure directories exist
for _dir in [CHECKPOINT_DIR, LOG_DIR, RESULTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ──────────────────────────────────────────────
# Dataset variants available
# ──────────────────────────────────────────────
DATASET_VARIANTS = {
    "clean": "SignLanguageDatasetResized-224_224",
    "noisy": "SignLanguageDatasetResized-224_224___Noisy",
    "plan": "SignLanguageDatasetResized-224_224___plan",
    "mixed": "SignLanguageDatasetResized-224_224___plan_Noisy mixed",
}

# ──────────────────────────────────────────────
# Default hyperparameters
# ──────────────────────────────────────────────
DEFAULT_CONFIG = {
    "dataset_root": None,                     # Set on first run
    "dataset_variant": "plan",                # Which variant to use
    "image_size": 224,
    "batch_size": 32,
    "num_workers": 4,
    "epochs_stage1": 10,                      # Frozen backbone
    "epochs_stage2": 40,                      # Full fine-tuning
    "lr_stage1": 1e-3,
    "lr_stage2": 1e-4,
    "weight_decay": 0.01,
    "early_stopping_patience": 7,
    "seed": 42,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "model_name": "convnext_v2_tiny",
    "pretrained": True,
    "mixed_precision": True,                  # AMP
}


def _load_config() -> dict:
    """Load config from JSON file, or return defaults."""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        # Merge with defaults (so new keys are always present)
        merged = {**DEFAULT_CONFIG, **saved}
        return merged
    return dict(DEFAULT_CONFIG)


def _save_config(cfg: dict):
    """Persist config to JSON file."""
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4, ensure_ascii=False)


def get_config() -> dict:
    """
    Return the full configuration dictionary.
    If dataset_root is not set, prompts the user interactively.
    """
    cfg = _load_config()
    if cfg["dataset_root"] is None or not os.path.isdir(cfg["dataset_root"]):
        cfg["dataset_root"] = _prompt_for_dataset_path()
        _save_config(cfg)
    return cfg


def get_dataset_path() -> str:
    """Return the dataset root directory path (prompts if not set)."""
    return get_config()["dataset_root"]


def set_dataset_path(path: str):
    """Manually set/update the dataset root path."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Directory does not exist: {path}")
    cfg = _load_config()
    cfg["dataset_root"] = path
    _save_config(cfg)
    print(f"✅ Dataset path saved: {path}")


def get_dataset_variant_path(cfg: dict = None) -> str:
    """Return the full path to the selected dataset variant folder."""
    if cfg is None:
        cfg = get_config()
    variant_key = cfg["dataset_variant"]
    variant_folder = DATASET_VARIANTS.get(variant_key, variant_key)
    full_path = os.path.join(cfg["dataset_root"], variant_folder)
    if not os.path.isdir(full_path):
        raise FileNotFoundError(
            f"Dataset variant folder not found: {full_path}\n"
            f"Available variants: {list(DATASET_VARIANTS.keys())}"
        )
    return full_path


def _prompt_for_dataset_path() -> str:
    """Interactively ask the user for the dataset root directory."""
    print("\n" + "=" * 60)
    print("  🔧  DATASET PATH CONFIGURATION")
    print("=" * 60)
    print("The dataset root directory has not been configured yet.")
    print("This is the folder containing the variant sub-folders:")
    for key, folder in DATASET_VARIANTS.items():
        print(f"   • {key}: {folder}")
    print()

    while True:
        path = input("Enter the dataset root directory path: ").strip().strip('"').strip("'")
        path = os.path.abspath(path)
        if os.path.isdir(path):
            # Verify at least one variant exists
            found_any = False
            for folder in DATASET_VARIANTS.values():
                if os.path.isdir(os.path.join(path, folder)):
                    found_any = True
                    break
            if found_any:
                print(f"✅ Dataset root verified: {path}")
                return path
            else:
                print(f"⚠️  No known dataset variant folders found in: {path}")
                print("   Please make sure the path contains the dataset sub-folders.")
        else:
            print(f"❌ Directory not found: {path}")
        print("   Please try again.\n")


def update_config(**kwargs):
    """Update specific config keys and save."""
    cfg = _load_config()
    for k, v in kwargs.items():
        if k in cfg:
            cfg[k] = v
        else:
            print(f"⚠️  Unknown config key: {k}")
    _save_config(cfg)
    print(f"✅ Config updated: {list(kwargs.keys())}")


# ──────────────────────────────────────────────
# CLI entry point — run to set/view config
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Bangla Sign Language — Config Manager")
    parser.add_argument("--set-path", type=str, help="Set dataset root path")
    parser.add_argument("--show", action="store_true", help="Show current config")
    parser.add_argument("--variant", type=str, choices=list(DATASET_VARIANTS.keys()),
                        help="Set dataset variant")
    args = parser.parse_args()

    if args.set_path:
        set_dataset_path(args.set_path)
    elif args.variant:
        update_config(dataset_variant=args.variant)
    elif args.show:
        cfg = _load_config()
        print("\n📋 Current Configuration:")
        print("-" * 40)
        for k, v in cfg.items():
            print(f"  {k}: {v}")
    else:
        # Default: get config (prompts if needed)
        cfg = get_config()
        print("\n📋 Active Configuration:")
        print("-" * 40)
        for k, v in cfg.items():
            print(f"  {k}: {v}")
