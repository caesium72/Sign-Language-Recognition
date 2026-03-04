# Bangla Sign Language Recognition 🤟

**Real-time Bangla sign language recognition using ConvNeXt V2 and MediaPipe.**

A deep learning system that recognizes **46 Bangla sign language gestures** (36 letters + 10 digits) from webcam video in real-time. Built with PyTorch, using ConvNeXt V2 (Tiny) with transfer learning for classification and MediaPipe Hands for hand detection.

---

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Real-Time Inference](#-real-time-inference)
- [Configuration](#-configuration)
- [Results](#-results)
- [References](#-references)

---

## ✨ Features

- **ConvNeXt V2 Tiny** — state-of-the-art ConvNet backbone (2023) with FCMAE pretraining
- **Two-stage transfer learning** — frozen backbone → full fine-tuning
- **MediaPipe hand detection** — robust real-time hand tracking
- **Bangla Unicode rendering** — native Bangla character display in webcam view
- **Temporal smoothing** — stable predictions via majority voting over recent frames
- **Mixed precision (AMP)** — faster GPU training with automatic mixed precision
- **TensorBoard logging** — live loss/accuracy monitoring
- **Persistent configuration** — dataset path saved once, never asked again
- **Comprehensive evaluation** — confusion matrix, per-class accuracy, F1 scores

---

## 🏗️ Architecture

```
                    ┌──────────────┐
  Webcam Frame ───▶│  MediaPipe   │───▶ Hand Bounding Box
                    │   Hands      │
                    └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │  Crop + Pad  │───▶ 224×224 RGB
                    │  + Resize    │
                    └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ ConvNeXt V2  │───▶ 768-dim features
                    │   Tiny       │
                    │ (Backbone)   │
                    └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │  Classifier  │───▶ 46 classes
                    │   Head       │     (softmax)
                    │ LayerNorm →  │
                    │ FC(768→256)→ │
                    │ GELU → Drop →│
                    │ FC(256→46)   │
                    └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │  Temporal    │───▶ Final Prediction
                    │  Smoothing   │     + Confidence
                    └──────────────┘
```

### Why ConvNeXt V2?

ConvNeXt V2 (2023, [Liu et al.](https://arxiv.org/abs/2301.00808)) is a pure ConvNet that rivals Vision Transformers:

| Feature | ConvNeXt V2 | ViT | EfficientNet V2 |
|---------|------------|-----|-----------------|
| Architecture | Pure ConvNet | Transformer | EfficientNet |
| Self-supervised pretraining | ✅ FCMAE | ✅ MAE | ❌ |
| ImageNet-1K Top-1 (Tiny) | 83.0% | 81.8% | 83.6% |
| FLOPs (Tiny) | 4.5G | 17.6G | 6.7G |
| Research-friendly | ✅ Modular | ⚠️ Complex | ⚠️ NAS-based |
| Transfer learning | ✅ Excellent | ✅ Good | ✅ Good |

---

## 📁 Dataset

The dataset contains images of Bangla sign language gestures organized in ImageFolder structure:

| Variant | Folder | Classes | Description |
|---------|--------|---------|-------------|
| `clean` | `SignLanguageDatasetResized-224_224` | 46 | Base clean images |
| `noisy` | `SignLanguageDatasetResized-224_224___Noisy` | 36 | Letters with noise |
| `plan`  | `SignLanguageDatasetResized-224_224___plan` | 46 | Plain background |
| `mixed` | `SignLanguageDatasetResized-224_224___plan_Noisy mixed` | 46 | Combined |

**Classes:** 36 Bangla letters (অ, আ, ই, ... হ) + 10 Bangla digits (০–৯)

All images are **224×224 pixels**.

---

## ⚙️ Installation

### Prerequisites
- Python 3.9+
- NVIDIA GPU with CUDA (recommended) or CPU
- Webcam for real-time inference

### Setup

```bash
# Clone the repository
git clone https://github.com/caesium72/Sign-Language-Recognition.git
cd Sign-Language-Recognition

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Verify GPU

```python
import torch
print(torch.cuda.is_available())       # Should be True
print(torch.cuda.get_device_name(0))   # Your GPU name
```

---

## 🚀 Quick Start

### 1. Configure Dataset Path (one-time setup)

```bash
python config.py --set-path "H:\My Drive\SignLanguageRecognition\dataset"
```

Or just run any script — it will prompt you on first run and save the path automatically.

### 2. Explore Dataset

```bash
python explore_dataset.py
python explore_dataset.py --variant clean
```

### 3. Train Model

```bash
# Full training (default: 10 epochs stage 1 + 40 epochs stage 2)
python train.py

# Quick test (5 epochs total)
python train.py --epochs 5 --batch-size 16

# With specific variant
python train.py --variant plan --batch-size 32
```

### 4. Evaluate

```bash
python evaluate.py
python evaluate.py --checkpoint checkpoints/best_model.pth
```

### 5. Real-Time Webcam Inference

```bash
python inference.py
python inference.py --camera 0 --threshold 0.5
```

**Controls:**
- `q` — Quit
- `s` — Take screenshot

---

## 📂 Project Structure

```
Sign-Language-Recognition/
├── config.py              # Persistent config manager (dataset path, hyperparams)
├── dataset.py             # Dataset loading, splitting, augmentation
├── model.py               # ConvNeXt V2 Tiny model with custom head
├── train.py               # Two-stage training pipeline
├── evaluate.py            # Test set evaluation & visualization
├── inference.py           # Real-time webcam inference with MediaPipe
├── utils.py               # Helpers (AverageMeter, EarlyStopping, plotting)
├── explore_dataset.py     # Dataset statistics & visualization
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── dataset_config.json    # Auto-generated (stores your dataset path)
├── class_mapping.json     # Auto-generated (Bangla character ↔ index)
├── checkpoints/           # Saved model weights
│   └── best_model.pth
├── logs/                  # TensorBoard logs
│   └── run_YYYYMMDD_HHMMSS/
└── results/               # Evaluation outputs
    ├── confusion_matrix.png
    ├── per_class_accuracy.png
    ├── training_curves.png
    ├── classification_report.txt
    └── evaluation_results.json
```

---

## 🏋️ Training

### Two-Stage Strategy

| Stage | Epochs | Backbone | Learning Rate | Purpose |
|-------|--------|----------|--------------|---------|
| 1 | 10 | 🔒 Frozen | 1e-3 | Train classifier head quickly |
| 2 | 40 | 🔓 Unfrozen | 1e-4 (head) / 1e-5 (backbone) | Full fine-tuning |

### Features
- **Optimizer:** AdamW with weight decay 0.01
- **Scheduler:** CosineAnnealingWarmRestarts
- **Early stopping:** patience=7 on validation accuracy
- **Label smoothing:** 0.1
- **Gradient clipping:** max norm 1.0
- **Mixed precision:** AMP for faster GPU training

### Data Augmentation (Training Only)
- Random horizontal flip (30%)
- Random rotation (±15°)
- Random affine (translate ±10%, scale 0.9–1.1)
- Color jitter (brightness, contrast, saturation, hue)
- Random perspective (20%, 30% probability)
- Random erasing (10%)

### Monitor Training

```bash
tensorboard --logdir logs/
```

### CLI Options

```bash
python train.py --help

# Override options:
  --epochs N          Total epochs (split 20/80 between stages)
  --epochs-s1 N       Stage 1 epochs only
  --epochs-s2 N       Stage 2 epochs only
  --batch-size N      Batch size
  --lr FLOAT          Stage 2 learning rate
  --variant NAME      Dataset variant (clean/noisy/plan/mixed)
  --no-pretrained     Train from scratch
```

---

## 📊 Evaluation

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth
```

**Outputs:**
- Confusion matrix heatmap (`results/confusion_matrix.png`)
- Per-class accuracy bar chart (`results/per_class_accuracy.png`)
- Classification report with precision/recall/F1 (`results/classification_report.txt`)
- JSON results (`results/evaluation_results.json`)

---

## 🎥 Real-Time Inference

```bash
python inference.py --camera 0 --threshold 0.5
```

### How It Works
1. **MediaPipe Hands** detects hand landmarks in the webcam frame
2. Hand region is cropped with padding and resized to 224×224
3. **ConvNeXt V2** classifies the hand sign
4. **Temporal smoothing** stabilizes predictions over 5 frames
5. Bangla character + confidence displayed on screen

### Display
- 🟢 Green box = high confidence (>80%)
- 🟡 Yellow box = moderate confidence (40–80%)
- Top-3 predictions panel in corner
- FPS counter

---

## ⚙️ Configuration

### First-Time Setup

Run any script — it will ask for your dataset path and save it:

```
🔧  DATASET PATH CONFIGURATION
Enter the dataset root directory path: H:\My Drive\SignLanguageRecognition\dataset
✅ Dataset root verified!
```

### Manual Config

```bash
# Set dataset path
python config.py --set-path "YOUR_DATASET_PATH"

# Change dataset variant
python config.py --variant mixed

# View current config
python config.py --show
```

### All config is stored in `dataset_config.json` — edit directly if needed.

---

## 📈 Results

*Results will be populated here after training.*

---

## 📚 References

1. **ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders**
   Woo, S., Debnath, S., Hu, R., Chen, X., Liu, Z., Kweon, I.S., & Xie, S. (2023).
   [arXiv:2301.00808](https://arxiv.org/abs/2301.00808)

2. **MediaPipe Hands: On-device Real-time Hand Tracking**
   Zhang, F., et al. (2020). [arXiv:2006.10214](https://arxiv.org/abs/2006.10214)

3. **PyTorch** — [pytorch.org](https://pytorch.org)

4. **timm (PyTorch Image Models)** — [github.com/huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models)

---

## 📄 License

This project is for academic/research use.

---

*md file generated with anthropic for Bangla Sign Language accessibility.*
