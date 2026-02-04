"""
Loss Functions for MCHF-Net

Includes Focal Loss for handling class imbalance and confidence regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for binary/multi-class classification.

    Addresses class imbalance by down-weighting well-classified examples.
    FL(pt) = -alpha * (1 - pt)^gamma * log(pt)

    Args:
        alpha: Weighting factor for the rare class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        reduction: Reduction method ('mean', 'sum', 'none')
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            inputs: Logits [B, num_classes]
            targets: Ground truth labels [B]

        Returns:
            Focal loss value
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)

        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class BinaryFocalLoss(nn.Module):
    """
    Binary Focal Loss for binary classification.

    Args:
        alpha: Weighting factor for positive class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        reduction: Reduction method
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            inputs: Logits [B] or [B, 1]
            targets: Binary labels [B] (0 or 1)

        Returns:
            Binary focal loss value
        """
        if inputs.dim() > 1:
            inputs = inputs.squeeze(-1)

        probs = torch.sigmoid(inputs)
        targets = targets.float()

        # Compute focal weights
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        # Focal loss
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        focal_loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Cross Entropy Loss.

    Regularizes the model by preventing overconfident predictions.

    Args:
        num_classes: Number of classes
        smoothing: Label smoothing factor (default: 0.1)
    """

    def __init__(self, num_classes: int = 2, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            inputs: Logits [B, num_classes]
            targets: Ground truth labels [B]

        Returns:
            Label smoothing loss value
        """
        log_probs = F.log_softmax(inputs, dim=-1)

        # Create smoothed targets
        with torch.no_grad():
            smooth_targets = torch.zeros_like(log_probs)
            smooth_targets.fill_(self.smoothing / (self.num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), self.confidence)

        loss = (-smooth_targets * log_probs).sum(dim=-1)
        return loss.mean()


class ConfidenceLoss(nn.Module):
    """
    Confidence Regularization Loss.

    Encourages the model to be uncertain on incorrect predictions
    and confident on correct predictions.

    Args:
        weight: Weight for confidence loss term (default: 0.1)
    """

    def __init__(self, weight: float = 0.1):
        super().__init__()
        self.weight = weight

    def forward(
        self,
        confidence: torch.Tensor,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            confidence: Predicted confidence [B, 1] or [B]
            predictions: Class predictions [B]
            targets: Ground truth labels [B]

        Returns:
            Confidence regularization loss
        """
        if confidence.dim() > 1:
            confidence = confidence.squeeze(-1)

        # Correctness indicator
        correctness = (predictions == targets).float()

        # MSE between confidence and correctness
        loss = F.mse_loss(confidence, correctness)

        return self.weight * loss


class CombinedLoss(nn.Module):
    """
    Combined loss for MCHF-Net training.

    Combines classification loss with confidence regularization.

    Args:
        cls_loss: Classification loss ('focal', 'ce', 'label_smooth')
        alpha: Focal loss alpha
        gamma: Focal loss gamma
        smoothing: Label smoothing factor
        confidence_weight: Weight for confidence loss
    """

    def __init__(
        self,
        cls_loss: str = 'focal',
        alpha: float = 0.25,
        gamma: float = 2.0,
        smoothing: float = 0.1,
        confidence_weight: float = 0.1,
        num_classes: int = 2
    ):
        super().__init__()

        if cls_loss == 'focal':
            self.classification_loss = FocalLoss(alpha=alpha, gamma=gamma)
        elif cls_loss == 'label_smooth':
            self.classification_loss = LabelSmoothingLoss(
                num_classes=num_classes, smoothing=smoothing
            )
        else:
            self.classification_loss = nn.CrossEntropyLoss()

        self.confidence_loss = ConfidenceLoss(weight=confidence_weight)

    def forward(
        self,
        logits: torch.Tensor,
        confidence: Optional[torch.Tensor],
        targets: torch.Tensor
    ) -> dict:
        """
        Args:
            logits: Classification logits [B, num_classes]
            confidence: Predicted confidence [B, 1] or None
            targets: Ground truth labels [B]

        Returns:
            Dictionary with 'total', 'classification', and 'confidence' losses
        """
        cls_loss = self.classification_loss(logits, targets)

        if confidence is not None:
            predictions = logits.argmax(dim=-1)
            conf_loss = self.confidence_loss(confidence, predictions, targets)
            total_loss = cls_loss + conf_loss
        else:
            conf_loss = torch.tensor(0.0, device=logits.device)
            total_loss = cls_loss

        return {
            'total': total_loss,
            'classification': cls_loss,
            'confidence': conf_loss
        }
