"""
Visualization Utilities for MCHF-Net

Includes confusion matrices, ROC curves, training curves, and attention maps.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
import torch
from sklearn.metrics import confusion_matrix, roc_curve, auc
import os


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    normalize: bool = True,
    title: str = 'Confusion Matrix',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
):
    """
    Plot confusion matrix.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: Names for each class
        normalize: Whether to normalize values
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    if class_names is None:
        class_names = [f'Class {i}' for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt='.2%' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str = 'ROC Curve',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
):
    """
    Plot ROC curve.

    Args:
        y_true: Ground truth labels
        y_proba: Prediction probabilities
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    if len(y_proba.shape) > 1 and y_proba.shape[1] > 1:
        y_proba = y_proba[:, 1]

    fpr, tpr, _ = roc_curve(y_true, y_proba.flatten())
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str = 'Training Curves',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
):
    """
    Plot training curves (loss and accuracy).

    Args:
        history: Training history dictionary
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Loss curves
    ax = axes[0]
    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy curves
    ax = axes[1]
    ax.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    ax.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Learning rate
    ax = axes[2]
    ax.plot(epochs, history['lr'], 'g-')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_fold_comparison(
    fold_results: List[Dict[str, float]],
    metrics: List[str] = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc'],
    title: str = 'Cross-Validation Results',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
):
    """
    Plot comparison across folds.

    Args:
        fold_results: List of results dictionaries per fold
        metrics: Metrics to plot
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    num_folds = len(fold_results)
    x = np.arange(num_folds)
    width = 0.15

    fig, ax = plt.subplots(figsize=figsize)

    for i, metric in enumerate(metrics):
        values = [r[metric] for r in fold_results]
        ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())

    ax.set_xlabel('Fold')
    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels([f'Fold {i}' for i in range(num_folds)])
    ax.legend(loc='lower right')
    ax.set_ylim([0.9, 1.0])  # Adjust based on expected performance
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_triplet(
    triplet: np.ndarray,
    title: str = 'Holographic Triplet',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 5)
):
    """
    Visualize a holographic triplet (Amplitude, Phase, Reconstructed).

    Args:
        triplet: Image triplet [3, H, W] or [H, W, 3]
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    if triplet.shape[0] == 3:
        triplet = triplet.transpose(1, 2, 0)

    channel_names = ['Amplitude', 'Phase', 'Reconstructed']

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for i, (ax, name) in enumerate(zip(axes, channel_names)):
        ax.imshow(triplet[:, :, i], cmap='gray')
        ax.set_title(name)
        ax.axis('off')

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_attention_maps(
    image: np.ndarray,
    channel_attention: np.ndarray,
    spatial_attention: np.ndarray,
    title: str = 'Attention Maps',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 5)
):
    """
    Visualize attention maps from MCHF-Net.

    Args:
        image: Input image [H, W] or [H, W, 3]
        channel_attention: Channel attention weights
        spatial_attention: Spatial attention map [H', W']
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Original image
    ax = axes[0]
    if len(image.shape) == 3:
        ax.imshow(image[:, :, 2], cmap='gray')  # Show reconstructed channel
    else:
        ax.imshow(image, cmap='gray')
    ax.set_title('Input Image')
    ax.axis('off')

    # Channel attention
    ax = axes[1]
    if len(channel_attention.shape) > 1:
        channel_attention = channel_attention.flatten()
    ax.bar(range(len(channel_attention)), channel_attention)
    ax.set_title('Channel Attention Weights')
    ax.set_xlabel('Channel')
    ax.set_ylabel('Weight')

    # Spatial attention
    ax = axes[2]
    im = ax.imshow(spatial_attention, cmap='jet')
    ax.set_title('Spatial Attention Map')
    ax.axis('off')
    plt.colorbar(im, ax=ax)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_results_table(
    base_results: Dict[str, float],
    our_results: Dict[str, float],
    metrics: List[str] = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
) -> str:
    """
    Create comparison table between base paper and our results.

    Args:
        base_results: Results from base paper
        our_results: Our results
        metrics: Metrics to compare

    Returns:
        Markdown formatted table
    """
    lines = [
        "| Metric | Base (MobileNetV2) | Ours (MCHF-Net) | Improvement |",
        "|--------|-------------------|-----------------|-------------|"
    ]

    metric_names = {
        'accuracy': 'Accuracy',
        'precision': 'Precision',
        'recall': 'Recall',
        'f1_score': 'F1-Score',
        'auc_roc': 'AUC-ROC'
    }

    for metric in metrics:
        name = metric_names.get(metric, metric)
        base_val = base_results.get(metric, 0)
        our_val = our_results.get(metric, 0)
        improvement = our_val - base_val

        if metric == 'auc_roc':
            lines.append(
                f"| {name:12s} | {base_val:.4f} | {our_val:.4f} | {improvement:+.4f} |"
            )
        else:
            lines.append(
                f"| {name:12s} | {base_val*100:.2f}% | {our_val*100:.2f}% | {improvement*100:+.2f}% |"
            )

    return '\n'.join(lines)
