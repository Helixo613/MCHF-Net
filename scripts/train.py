#!/usr/bin/env python3
"""
Training Script for MCHF-Net

Train on a single fold or all folds with cross-validation.

Usage:
    python train.py --config configs/config.yaml --fold 0
    python train.py --config configs/config.yaml --all-folds
"""

import argparse
import os
import sys
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import logging

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import create_fold_datasets
from data.transforms import get_train_transforms, get_val_transforms, get_light_train_transforms
from models.mchf_net import MCHFNet, create_model
from models.losses import CombinedLoss
from training.trainer import Trainer, create_optimizer, create_scheduler
from training.evaluator import Evaluator, format_results
from utils.config import Config
from utils.visualization import plot_training_curves, plot_confusion_matrix, plot_roc_curve


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_logging(log_dir: str, experiment_name: str):
    """Setup logging configuration."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'{experiment_name}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def train_fold(config: Config, fold: int, device: str = 'cuda'):
    """
    Train model on a single fold.

    Args:
        config: Configuration object
        fold: Fold number (0-4)
        device: Device to use

    Returns:
        Evaluation results for the fold
    """
    logger = logging.getLogger(__name__)
    logger.info(f"\n{'='*50}")
    logger.info(f"Training Fold {fold}")
    logger.info(f"{'='*50}")

    # Get transforms
    if config.augmentation.light_augmentation:
        train_transform = get_light_train_transforms(config.data.img_size)
    else:
        train_transform = get_train_transforms(config.data.img_size)
    val_transform = get_val_transforms(config.data.img_size)

    # Create datasets
    train_dataset, val_dataset = create_fold_datasets(
        fold=fold,
        data_root=config.data.root_dir,
        img_dir=config.get_img_dir(),
        train_transform=train_transform,
        val_transform=val_transform
    )

    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Class distribution (train): {train_dataset.get_class_distribution()}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True
    )

    # Create model
    model = create_model(
        model_type='mchf_net',
        backbone=config.model.backbone,
        num_classes=config.model.num_classes,
        pretrained=config.model.pretrained,
        dropout=config.model.dropout,
        use_confidence=config.model.use_confidence
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        optimizer_name=config.training.optimizer,
        lr=config.training.lr,
        weight_decay=config.training.weight_decay
    )

    scheduler = create_scheduler(
        optimizer,
        scheduler_name=config.training.scheduler,
        epochs=config.training.epochs
    )

    # Create loss function
    criterion = CombinedLoss(
        cls_loss=config.training.loss,
        alpha=config.training.focal_alpha,
        gamma=config.training.focal_gamma,
        confidence_weight=config.training.confidence_weight,
        num_classes=config.model.num_classes
    )

    # Create evaluator
    evaluator = Evaluator(num_classes=config.model.num_classes)

    # Create trainer
    checkpoint_dir = config.get_checkpoint_path(fold)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device,
        mixed_precision=config.training.mixed_precision,
        gradient_clip=config.training.gradient_clip,
        checkpoint_dir=checkpoint_dir,
        evaluator=evaluator
    )

    # Train
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config.training.epochs,
        early_stopping_patience=config.training.early_stopping_patience,
        save_best=True,
        metric='accuracy'
    )

    # Load best model and evaluate
    trainer.load_checkpoint('best_model.pth')
    val_loss, results = trainer.validate(val_loader)

    logger.info(f"\nFold {fold} Final Results:")
    logger.info(format_results(results))

    # Save plots
    plot_dir = os.path.join(checkpoint_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    plot_training_curves(
        history,
        title=f'Fold {fold} Training Curves',
        save_path=os.path.join(plot_dir, 'training_curves.png')
    )

    return results, history


def main():
    parser = argparse.ArgumentParser(description='Train MCHF-Net')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--fold', type=int, default=0,
                        help='Fold number to train (0-4)')
    parser.add_argument('--all-folds', action='store_true',
                        help='Train on all folds')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')

    args = parser.parse_args()

    # Load config
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        args.config
    )
    config = Config.from_yaml(config_path)

    # Setup
    set_seed(config.seed)
    setup_logging(config.log_dir, config.experiment_name)
    logger = logging.getLogger(__name__)

    logger.info(f"Configuration:\n{config}")

    # Check device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        device = 'cpu'

    logger.info(f"Using device: {device}")

    if args.all_folds:
        # Train all folds
        all_results = []
        for fold in range(config.data.num_folds):
            results, _ = train_fold(config, fold, device)
            all_results.append(results)

        # Print aggregated results
        logger.info("\n" + "="*50)
        logger.info("Cross-Validation Results (Mean +/- Std)")
        logger.info("="*50)

        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc',
                   'balanced_accuracy', 'mcc']
        for metric in metrics:
            values = [getattr(r, metric) for r in all_results]
            logger.info(f"{metric:20s}: {np.mean(values):.4f} +/- {np.std(values):.4f}")

    else:
        # Train single fold
        results, history = train_fold(config, args.fold, device)

    logger.info("Training complete!")


if __name__ == '__main__':
    main()
