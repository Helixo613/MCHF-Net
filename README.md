# MCHF-Net: Multi-Channel Holographic Fusion Network for Microplastic Detection

A deep learning framework for automated detection of microplastics in water samples using digital holographic microscopy. MCHF-Net processes multi-channel holographic image triplets (Amplitude, Phase, Reconstructed) through parallel feature extraction pathways with attention-based fusion, achieving robust binary classification with built-in uncertainty quantification.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Results](#results)
- [License](#license)

## Overview

Microplastic pollution is an increasingly critical environmental concern, and scalable detection methods are essential for monitoring efforts. Digital holographic microscopy (DHM) enables label-free, non-destructive imaging of microscopic particles in water samples, producing multi-channel representations that encode both amplitude and phase information.

MCHF-Net is designed to exploit the complementary information present in holographic triplets. Rather than treating the three channels as a standard RGB image, the model processes each channel through an independent feature extraction backbone and learns to fuse the resulting representations using channel and spatial attention mechanisms. This approach allows the network to discover which holographic channels and spatial regions are most discriminative for microplastic identification.

Key contributions:

- **Multi-channel fusion architecture** that processes amplitude, phase, and reconstructed holographic channels through parallel backbones before attention-guided feature fusion
- **Dual attention mechanism** combining channel attention (SE-Net style) and spatial attention (CBAM-inspired) to learn channel importance and focus on particle regions
- **Uncertainty-aware predictions** through a dedicated confidence estimation head, enabling the model to flag low-confidence detections for manual review
- **Explainability support** via Grad-CAM visualizations and attention map analysis, providing interpretable evidence for model decisions

## Architecture

```
Input [B, 3, 224, 224]
        |
        v
  Split into 3 channels
  (Amplitude, Phase, Reconstructed)
        |
        v
  3x Parallel EfficientNet Backbones
  (shared architecture, independent weights)
        |
        v
  Feature Concatenation [B, feat_dim*3, H', W']
        |
        v
  Channel Attention (squeeze-excitation)
        |
        v
  Spatial Attention (conv-based)
        |
        v
  Global Average Pooling
        |
   +---------+---------+
   |                   |
   v                   v
Classification      Confidence
Head [B, 2]         Head [B, 1]
```

The model supports multiple backbone variants (EfficientNet B0-B5, ResNet, MobileNetV2, ConvNeXt) and includes a lightweight variant (MCHFNetLite) for resource-constrained deployments.

## Dataset

This project uses the **HMPD-Gen** (Holographic Microplastic Dataset) consisting of 30,324 BMP images arranged as 10,108 triplets. Each triplet contains three views of a sample:

| Channel | Suffix | Description |
|---------|--------|-------------|
| Amplitude | `_A.bmp` | Encodes intensity/absorption information |
| Phase | `_P.bmp` | Encodes optical path length and refractive index |
| Reconstructed | `_R.bmp` | Numerical reconstruction of the hologram |

The dataset is split into 5 pre-defined folds for cross-validation, with ground truth labels in `staticFolding/GT/` as CSV files (`train_0.csv` through `train_4.csv` and corresponding `test_*.csv` files).

**Note:** The dataset is not included in this repository due to its size. It should be downloaded separately and placed at the path specified in the configuration file.

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)

### Setup

```bash
git clone https://github.com/Helixo613/MCHF-Net.git
cd MCHF-Net

pip install -r requirements.txt
```

### Verify Installation

```bash
python scripts/test_setup.py
```

This script checks that all dependencies are installed, CUDA is available, the model can be instantiated, and the dataset path is accessible.

## Usage

### Training a Single Fold

```bash
python scripts/train.py --config configs/config.yaml --fold 0
```

### Training All 5 Folds

```bash
python scripts/train.py --config configs/config.yaml --all-folds
```

### Quick Validation Run

For a quick test with reduced epochs and lighter augmentation:

```bash
python scripts/train.py --config configs/config_quick.yaml --fold 0
```

### Generate Sample Outputs

To verify the pipeline without running a full training session:

```bash
python scripts/generate_sample_outputs.py
```

### Kaggle Training

The `notebooks/` directory contains Jupyter notebooks configured for Kaggle GPU environments. To run on Kaggle:

1. Upload the dataset as a Kaggle dataset
2. Set `DATA_ROOT` to `/kaggle/input/seaada/HMPD-Gen` in the notebook
3. Select a GPU P100 accelerator
4. Run all cells

Primary notebooks:
- `notebooks/kaggle_training_v3_final.ipynb` -- Training with explainability and uncertainty quantification
- `notebooks/training/kaggle_training_v4_complete.ipynb` -- Full pipeline including Grad-CAM, baseline comparisons, and ablation studies

## Configuration

All hyperparameters are managed through YAML configuration files in `configs/`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.backbone` | `efficientnet_b3` | Backbone architecture (b0-b5, resnet50, mobilenetv2, convnext) |
| `model.dropout` | `0.3` | Dropout rate (0.5 recommended for small datasets) |
| `model.use_confidence` | `true` | Enable uncertainty estimation head |
| `training.epochs` | `100` | Maximum training epochs |
| `training.batch_size` | `32` | Batch size |
| `training.lr` | `1e-4` | Learning rate (3e-5 recommended for fine-tuning) |
| `training.loss` | `focal` | Loss function (focal, ce, label_smooth) |
| `training.early_stopping_patience` | `15` | Epochs to wait before early stopping |
| `training.mixed_precision` | `true` | Enable automatic mixed precision |
| `data.img_size` | `224` | Input image resolution |

## Project Structure

```
.
├── configs/
│   ├── config.yaml              # Full training configuration
│   └── config_quick.yaml        # Quick test configuration
├── models/
│   ├── mchf_net.py              # MCHFNet and MCHFNetLite architectures
│   ├── attention.py             # Channel and spatial attention modules
│   └── losses.py                # Focal, label smoothing, and confidence losses
├── training/
│   ├── trainer.py               # Training loop with mixed precision and early stopping
│   └── evaluator.py             # Evaluation metrics computation
├── data/
│   ├── dataset.py               # HolographicTripletDataset loader
│   └── transforms.py            # Augmentation pipelines (Albumentations)
├── scripts/
│   ├── train.py                 # Main training entry point
│   ├── test_setup.py            # Environment verification
│   └── generate_sample_outputs.py
├── utils/
│   ├── config.py                # YAML configuration management
│   └── visualization.py         # Plotting utilities
├── notebooks/                   # Jupyter notebooks for Kaggle training and analysis
├── paper/                       # Paper drafts and figures
├── requirements.txt
└── README.md
```

## Results

The model is evaluated using 5-fold cross-validation with the following metrics:

- Accuracy
- Precision, Recall, F1-Score
- AUC-ROC
- Balanced Accuracy
- Matthews Correlation Coefficient (MCC)
- Expected Calibration Error (ECE)

Training includes anti-overfitting measures such as early stopping, label smoothing, focal loss for class imbalance, aggressive data augmentation (geometric transforms, intensity perturbations, optical distortions, cutout regularization), and gradient clipping.

Grad-CAM visualizations and attention maps are generated to provide interpretable evidence of model decisions, showing which spatial regions and holographic channels contribute most to predictions.

## License

This project is developed for academic research purposes.
