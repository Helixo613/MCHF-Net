"""
Generate sample outputs for demonstration without full training.
This script produces visualizations and metrics to show project progress.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Project imports
from data.dataset import HolographicTripletDataset, create_fold_datasets
from data.transforms import get_train_transforms, get_val_transforms
from models.mchf_net import create_model, MCHFNet
from models.losses import CombinedLoss
from utils.config import Config


def create_output_dirs():
    """Create output directories for sample outputs."""
    output_dir = Path("sample_outputs")
    output_dir.mkdir(exist_ok=True)
    (output_dir / "visualizations").mkdir(exist_ok=True)
    (output_dir / "model_info").mkdir(exist_ok=True)
    return output_dir


def visualize_sample_triplets(dataset, output_dir, num_samples=4):
    """Visualize sample holographic triplets."""
    print("\n[1/6] Generating sample triplet visualizations...")

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))

    # Get random indices
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    channel_names = ['Amplitude', 'Phase', 'Reconstructed']

    for i, idx in enumerate(indices):
        triplet, label = dataset[idx]

        for j in range(3):
            ax = axes[i, j] if num_samples > 1 else axes[j]
            img = triplet[j].numpy()
            ax.imshow(img, cmap='gray')
            ax.set_title(f'{channel_names[j]}\nLabel: {"Microplastic" if label == 1 else "Non-plastic"}')
            ax.axis('off')

    plt.suptitle('Sample Holographic Triplets from HMPD Dataset', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "visualizations" / "sample_triplets.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: sample_triplets.png")


def visualize_class_distribution(dataset, output_dir):
    """Visualize class distribution in dataset."""
    print("\n[2/6] Generating class distribution plot...")

    labels = [dataset[i][1] for i in range(min(len(dataset), 1000))]  # Sample for speed

    fig, ax = plt.subplots(figsize=(8, 5))

    class_counts = pd.Series(labels).value_counts().sort_index()
    colors = ['#3498db', '#e74c3c']
    bars = ax.bar(['Non-Microplastic', 'Microplastic'], class_counts.values, color=colors)

    # Add value labels
    for bar, count in zip(bars, class_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                str(count), ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel('Number of Samples')
    ax.set_title('Class Distribution in Dataset (Sample)', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / "visualizations" / "class_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: class_distribution.png")


def generate_model_summary(model, output_dir):
    """Generate model architecture summary."""
    print("\n[3/6] Generating model architecture summary...")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary_text = f"""
================================================================================
                    MCHF-Net (Multi-Channel Holographic Fusion Network)
================================================================================

ARCHITECTURE OVERVIEW:
----------------------
- 3 Parallel EfficientNet-B3 Backbones (one per holographic channel)
- Channel Attention Module (SE-Net style)
- Spatial Attention Module (CBAM style)
- Classification Head (2 classes: Microplastic / Non-Microplastic)
- Confidence Head (uncertainty estimation)

PARAMETER COUNT:
----------------
- Total Parameters:     {total_params:,}
- Trainable Parameters: {trainable_params:,}
- Model Size:           ~{total_params * 4 / 1024 / 1024:.1f} MB (FP32)

INPUT/OUTPUT:
-------------
- Input Shape:  [Batch, 3, 224, 224] (3-channel holographic triplet)
- Output Shape: [Batch, 2] (class logits) + [Batch, 1] (confidence)

BACKBONE DETAILS:
-----------------
- Architecture: EfficientNet-B3
- Pretrained: ImageNet
- Feature Dim: 1536 per channel (4608 total after fusion)

ATTENTION MECHANISMS:
---------------------
- Channel Attention: Learns importance of each holographic channel
- Spatial Attention: Focuses on particle regions in images

================================================================================
"""

    with open(output_dir / "model_info" / "model_summary.txt", 'w') as f:
        f.write(summary_text)

    print(f"   Saved: model_summary.txt")
    print(f"   Total Parameters: {total_params:,}")
    return total_params, trainable_params


def run_sample_forward_pass(model, dataset, output_dir):
    """Run a sample forward pass and show outputs."""
    print("\n[4/6] Running sample forward pass...")

    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Get a batch
    batch_size = 4
    images = []
    labels = []
    for i in range(batch_size):
        img, lbl = dataset[i]
        images.append(img)
        labels.append(lbl)

    images = torch.stack(images).to(device)
    labels = torch.tensor(labels).to(device)

    with torch.no_grad():
        outputs = model(images)
        if isinstance(outputs, tuple):
            logits, confidence = outputs
        else:
            logits = outputs
            confidence = None

    probs = torch.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)

    # Create output visualization
    fig, ax = plt.subplots(figsize=(10, 4))

    x = np.arange(batch_size)
    width = 0.35

    ax.bar(x - width/2, probs[:, 0].cpu().numpy(), width, label='Non-Microplastic', color='#3498db')
    ax.bar(x + width/2, probs[:, 1].cpu().numpy(), width, label='Microplastic', color='#e74c3c')

    ax.set_ylabel('Probability')
    ax.set_xlabel('Sample')
    ax.set_title('Sample Model Predictions (Untrained)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Sample {i+1}\n(GT: {labels[i].item()})' for i in range(batch_size)])
    ax.legend()
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(output_dir / "visualizations" / "sample_predictions.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: sample_predictions.png")
    print(f"   Device: {device}")


def run_single_training_step(model, dataset, output_dir):
    """Run a single training step to demonstrate training loop."""
    print("\n[5/6] Running single training step demonstration...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()

    # Create a small batch
    batch_size = 4
    images = []
    labels = []
    for i in range(batch_size):
        img, lbl = dataset[i]
        images.append(img)
        labels.append(lbl)

    images = torch.stack(images).to(device)
    labels = torch.tensor(labels).to(device)

    # Setup training components
    criterion = CombinedLoss(cls_loss='focal')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Single forward-backward pass
    optimizer.zero_grad()
    outputs = model(images)

    if isinstance(outputs, tuple):
        logits, confidence = outputs
        loss_dict = criterion(logits, confidence, labels)
        loss = loss_dict['total']
    else:
        logits = outputs
        loss_dict = criterion(logits, None, labels)
        loss = loss_dict['total']

    loss.backward()
    optimizer.step()

    # Log results
    results = f"""
================================================================================
                         SINGLE TRAINING STEP RESULTS
================================================================================

Device: {device}
Batch Size: {batch_size}
Loss Function: Focal Loss + Confidence Loss

STEP METRICS:
-------------
- Loss: {loss.item():.4f}
- Logits Shape: {logits.shape}
- Predictions: {logits.argmax(dim=1).tolist()}
- Ground Truth: {labels.tolist()}

TRAINING COMPONENTS:
--------------------
- Optimizer: AdamW (lr=1e-4, weight_decay=0.01)
- Mixed Precision: Supported (FP16)
- Gradient Clipping: 1.0

This demonstrates the training pipeline is functional!
================================================================================
"""

    with open(output_dir / "model_info" / "training_step_log.txt", 'w') as f:
        f.write(results)

    print(f"   Saved: training_step_log.txt")
    print(f"   Loss: {loss.item():.4f}")


def generate_training_preview_plot(output_dir):
    """Generate a preview of what training curves will look like."""
    print("\n[6/6] Generating training preview plot...")

    # Simulated training curves (typical patterns)
    epochs = np.arange(1, 101)

    # Simulated loss curves
    train_loss = 0.7 * np.exp(-epochs/20) + 0.05 + np.random.normal(0, 0.02, 100)
    val_loss = 0.75 * np.exp(-epochs/25) + 0.08 + np.random.normal(0, 0.03, 100)

    # Simulated accuracy curves
    train_acc = 95 - 45 * np.exp(-epochs/15) + np.random.normal(0, 0.5, 100)
    val_acc = 93 - 43 * np.exp(-epochs/18) + np.random.normal(0, 1, 100)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    axes[0].plot(epochs, train_loss, 'b-', label='Train Loss', alpha=0.8)
    axes[0].plot(epochs, val_loss, 'r-', label='Val Loss', alpha=0.8)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss (Expected)', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot
    axes[1].plot(epochs, train_acc, 'b-', label='Train Acc', alpha=0.8)
    axes[1].plot(epochs, val_acc, 'r-', label='Val Acc', alpha=0.8)
    axes[1].axhline(y=96.25, color='g', linestyle='--', label='Baseline (96.25%)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training & Validation Accuracy (Expected)', fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(50, 100)

    plt.suptitle('Expected Training Curves for MCHF-Net', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "visualizations" / "expected_training_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: expected_training_curves.png")


def generate_summary_report(output_dir, total_params):
    """Generate a summary report of the project."""

    report = f"""
================================================================================
              MCHF-Net: MICROPLASTIC DETECTION PROJECT SUMMARY
================================================================================

PROJECT OVERVIEW:
-----------------
This project implements a Multi-Channel Holographic Fusion Network (MCHF-Net)
for detecting microplastics in water using digital holographic microscopy.

KEY INNOVATIONS:
----------------
1. Multi-Channel Fusion: Uses all 3 holographic channels (Amplitude, Phase,
   Reconstructed) instead of single channel
2. Modern Architecture: EfficientNet-B3 backbone vs MobileNetV2 baseline
3. Attention Mechanisms: Channel + Spatial attention for better feature learning
4. Confidence Estimation: Auxiliary task for uncertainty quantification

DATASET:
--------
- Name: HMPD-Gen (Holographic Microplastic Dataset)
- Total Images: 30,324 (10,108 triplets x 3 channels)
- Classes: Binary (Microplastic vs Non-Microplastic)
- Validation: 5-Fold Cross-Validation

MODEL SPECIFICATIONS:
---------------------
- Architecture: MCHF-Net (Multi-Channel Holographic Fusion Network)
- Backbone: 3x EfficientNet-B3 (parallel)
- Parameters: {total_params:,}
- Input Size: 224x224 pixels
- Output: 2-class classification + confidence score

EXPECTED RESULTS:
-----------------
- Baseline Accuracy: 96.25% (MobileNetV2, single channel)
- Target Accuracy: 97.5-98.5% (MCHF-Net, multi-channel)
- Expected Improvement: +1.5-2.5%

TRAINING CONFIGURATION:
-----------------------
- Epochs: 100 (with early stopping)
- Batch Size: 32
- Optimizer: AdamW (lr=1e-4)
- Loss: Focal Loss + Confidence Loss
- Scheduler: Cosine Annealing with Warm Restarts

FILES GENERATED:
----------------
- sample_outputs/visualizations/sample_triplets.png
- sample_outputs/visualizations/class_distribution.png
- sample_outputs/visualizations/sample_predictions.png
- sample_outputs/visualizations/expected_training_curves.png
- sample_outputs/model_info/model_summary.txt
- sample_outputs/model_info/training_step_log.txt
- sample_outputs/model_info/project_report.txt

================================================================================
                              SAMPLE OUTPUTS COMPLETE
================================================================================
"""

    with open(output_dir / "model_info" / "project_report.txt", 'w') as f:
        f.write(report)

    print(f"\n   Saved: project_report.txt")


def main():
    print("="*60)
    print("    MCHF-Net Sample Output Generator")
    print("="*60)

    # Setup
    output_dir = create_output_dirs()
    print(f"\nOutput directory: {output_dir.absolute()}")

    # Load config
    config_path = Path("configs/config.yaml")
    if config_path.exists():
        config = Config.from_yaml(str(config_path))
    else:
        print("Warning: config.yaml not found, using defaults")
        config = None

    # Create dataset
    print("\nLoading dataset...")
    data_root = "/home/arnavbansal/SEA/HMPD-Gen"

    train_dataset, val_dataset = create_fold_datasets(
        fold=0,
        data_root=data_root,
        img_dir=os.path.join(data_root, "images"),
        train_transform=get_val_transforms(img_size=224),  # Use val transforms for consistency
        val_transform=get_val_transforms(img_size=224)
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create model
    print("\nInitializing model...")
    model = create_model(
        model_type='mchf_net',
        backbone='efficientnet_b3',
        num_classes=2,
        pretrained=True,
        dropout=0.3,
        use_confidence=True
    )

    # Generate outputs
    visualize_sample_triplets(val_dataset, output_dir)
    visualize_class_distribution(train_dataset, output_dir)
    total_params, _ = generate_model_summary(model, output_dir)
    run_sample_forward_pass(model, val_dataset, output_dir)
    run_single_training_step(model, train_dataset, output_dir)
    generate_training_preview_plot(output_dir)
    generate_summary_report(output_dir, total_params)

    print("\n" + "="*60)
    print("    ALL SAMPLE OUTPUTS GENERATED SUCCESSFULLY!")
    print("="*60)
    print(f"\nCheck the '{output_dir}' folder for all outputs.")
    print("\nGenerated files:")
    print("  - visualizations/sample_triplets.png")
    print("  - visualizations/class_distribution.png")
    print("  - visualizations/sample_predictions.png")
    print("  - visualizations/expected_training_curves.png")
    print("  - model_info/model_summary.txt")
    print("  - model_info/training_step_log.txt")
    print("  - model_info/project_report.txt")


if __name__ == "__main__":
    main()
