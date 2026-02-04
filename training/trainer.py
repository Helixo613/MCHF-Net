"""
Training Loop for MCHF-Net

Implements training with mixed precision, early stopping, checkpointing,
and comprehensive logging.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, Optional, Callable, Tuple
import numpy as np
from tqdm import tqdm
import logging

from .evaluator import Evaluator, EvaluationResults


class EarlyStopping:
    """Early stopping handler."""

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.0,
        mode: str = 'max'
    ):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for metrics like accuracy, 'min' for loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """
        Check if training should stop.

        Args:
            value: Current metric value

        Returns:
            True if should stop
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == 'max':
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


class Trainer:
    """
    Trainer class for MCHF-Net.

    Features:
    - Mixed precision training (AMP)
    - Gradient clipping
    - Learning rate scheduling
    - Early stopping
    - Model checkpointing
    - TensorBoard/wandb logging (optional)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: Callable,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        mixed_precision: bool = True,
        gradient_clip: float = 1.0,
        checkpoint_dir: str = 'checkpoints',
        evaluator: Optional[Evaluator] = None
    ):
        """
        Args:
            model: Model to train
            optimizer: Optimizer
            criterion: Loss function
            scheduler: Learning rate scheduler
            device: Device to use
            mixed_precision: Use automatic mixed precision
            gradient_clip: Max gradient norm
            checkpoint_dir: Directory for checkpoints
            evaluator: Evaluator instance
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.mixed_precision = mixed_precision
        self.gradient_clip = gradient_clip
        self.checkpoint_dir = checkpoint_dir
        self.evaluator = evaluator or Evaluator()

        # Mixed precision scaler
        self.scaler = GradScaler() if mixed_precision else None

        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'lr': []
        }

        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Setup logging
        self.logger = logging.getLogger(__name__)

    def train_epoch(
        self,
        train_loader: DataLoader
    ) -> Tuple[float, float]:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader

        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {self.current_epoch}')
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.mixed_precision:
                with autocast():
                    logits, confidence = self.model(inputs)
                    loss_dict = self.criterion(logits, confidence, targets)
                    loss = loss_dict['total']

                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, confidence = self.model(inputs)
                loss_dict = self.criterion(logits, confidence, targets)
                loss = loss_dict['total']

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.optimizer.step()

            # Statistics
            total_loss += loss.item() * inputs.size(0)
            _, predicted = logits.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100. * correct / total
            })

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader
    ) -> Tuple[float, EvaluationResults]:
        """
        Validate the model.

        Args:
            val_loader: Validation data loader

        Returns:
            Tuple of (average loss, evaluation results)
        """
        self.model.eval()
        total_loss = 0.0
        total = 0

        all_targets = []
        all_preds = []
        all_probs = []
        all_confidence = []

        for inputs, targets in tqdm(val_loader, desc='Validating'):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            logits, confidence = self.model(inputs)
            loss_dict = self.criterion(logits, confidence, targets)
            loss = loss_dict['total']

            total_loss += loss.item() * inputs.size(0)
            total += targets.size(0)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            if confidence is not None:
                all_confidence.extend(confidence.cpu().numpy())

        avg_loss = total_loss / total

        # Compute metrics
        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        y_proba = np.array(all_probs)
        conf = np.array(all_confidence) if all_confidence else None

        results = self.evaluator.compute_metrics(y_true, y_pred, y_proba, conf)

        return avg_loss, results

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        early_stopping_patience: int = 15,
        save_best: bool = True,
        metric: str = 'accuracy'
    ) -> Dict:
        """
        Full training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            early_stopping_patience: Patience for early stopping
            save_best: Whether to save best model
            metric: Metric to monitor for early stopping

        Returns:
            Training history dictionary
        """
        early_stopping = EarlyStopping(patience=early_stopping_patience, mode='max')

        for epoch in range(epochs):
            self.current_epoch = epoch

            # Train
            train_loss, train_acc = self.train_epoch(train_loader)

            # Validate
            val_loss, val_results = self.validate(val_loader)

            # Get monitored metric
            if metric == 'accuracy':
                current_metric = val_results.accuracy
            elif metric == 'f1_score':
                current_metric = val_results.f1_score
            elif metric == 'auc_roc':
                current_metric = val_results.auc_roc
            else:
                current_metric = val_results.accuracy

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_results.accuracy)
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])

            # Logging
            self.logger.info(
                f"Epoch {epoch}: "
                f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
                f"Val Loss={val_loss:.4f}, Val Acc={val_results.accuracy:.4f}, "
                f"Val F1={val_results.f1_score:.4f}, Val AUC={val_results.auc_roc:.4f}"
            )

            print(
                f"Epoch {epoch}: "
                f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
                f"Val Loss={val_loss:.4f}, Val Acc={val_results.accuracy:.4f}"
            )

            # Save best model
            if save_best and current_metric > self.best_metric:
                self.best_metric = current_metric
                self.save_checkpoint('best_model.pth', val_results)
                print(f"  -> New best model saved! {metric}={current_metric:.4f}")

            # Learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(current_metric)
                else:
                    self.scheduler.step()

            # Early stopping
            if early_stopping(current_metric):
                print(f"Early stopping triggered at epoch {epoch}")
                break

        # Save final model
        self.save_checkpoint('final_model.pth', val_results)

        return self.history

    def save_checkpoint(
        self,
        filename: str,
        results: Optional[EvaluationResults] = None
    ):
        """
        Save model checkpoint.

        Args:
            filename: Checkpoint filename
            results: Optional evaluation results to save
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'history': self.history
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if results is not None:
            checkpoint['results'] = {
                'accuracy': results.accuracy,
                'precision': results.precision,
                'recall': results.recall,
                'f1_score': results.f1_score,
                'auc_roc': results.auc_roc
            }

        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, path)

    def load_checkpoint(self, filename: str):
        """
        Load model checkpoint.

        Args:
            filename: Checkpoint filename
        """
        path = os.path.join(self.checkpoint_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_metric = checkpoint['best_metric']
        self.history = checkpoint['history']

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])


def create_optimizer(
    model: nn.Module,
    optimizer_name: str = 'adamw',
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    **kwargs
) -> torch.optim.Optimizer:
    """
    Create optimizer.

    Args:
        model: Model to optimize
        optimizer_name: Name of optimizer
        lr: Learning rate
        weight_decay: Weight decay
        **kwargs: Additional optimizer arguments

    Returns:
        Optimizer instance
    """
    params = model.parameters()

    if optimizer_name.lower() == 'adamw':
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == 'adam':
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == 'sgd':
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9, **kwargs)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str = 'cosine_warm_restarts',
    epochs: int = 100,
    **kwargs
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Create learning rate scheduler.

    Args:
        optimizer: Optimizer
        scheduler_name: Name of scheduler
        epochs: Total training epochs
        **kwargs: Additional scheduler arguments

    Returns:
        Scheduler instance
    """
    if scheduler_name == 'cosine_warm_restarts':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
    elif scheduler_name == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )
    elif scheduler_name == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.1
        )
    elif scheduler_name == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
