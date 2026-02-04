"""
Evaluation Metrics for MCHF-Net

Comprehensive evaluation including base paper metrics and additional metrics
for better understanding model performance.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
    matthews_corrcoef,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class EvaluationResults:
    """Container for evaluation results."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc_roc: float
    balanced_accuracy: float
    mcc: float
    confusion_matrix: np.ndarray
    ece: Optional[float] = None
    avg_confidence: Optional[float] = None


class Evaluator:
    """
    Evaluator class for computing comprehensive metrics.

    Computes metrics matching base paper + additional metrics:
    - Base paper: Accuracy, Precision, Recall, F1, AUC-ROC, Confusion Matrix
    - Additional: Balanced Accuracy, MCC, ECE (Expected Calibration Error)
    """

    def __init__(self, num_classes: int = 2, average: str = 'weighted'):
        """
        Args:
            num_classes: Number of classes
            average: Averaging method for multi-class metrics
        """
        self.num_classes = num_classes
        self.average = average

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        confidence: Optional[np.ndarray] = None
    ) -> EvaluationResults:
        """
        Compute all evaluation metrics.

        Args:
            y_true: Ground truth labels [N]
            y_pred: Predicted labels [N]
            y_proba: Prediction probabilities [N, num_classes] or [N] for binary
            confidence: Model confidence scores [N]

        Returns:
            EvaluationResults dataclass
        """
        # Basic metrics
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average=self.average, zero_division=0)
        rec = recall_score(y_true, y_pred, average=self.average, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=self.average, zero_division=0)

        # Balanced accuracy (better for imbalanced data)
        bal_acc = balanced_accuracy_score(y_true, y_pred)

        # Matthews Correlation Coefficient
        mcc = matthews_corrcoef(y_true, y_pred)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        # AUC-ROC (requires probability scores)
        auc = 0.0
        if y_proba is not None:
            try:
                if len(y_proba.shape) == 1 or y_proba.shape[1] == 1:
                    # Binary case with single probability
                    auc = roc_auc_score(y_true, y_proba.flatten())
                else:
                    # Multi-class case
                    auc = roc_auc_score(
                        y_true, y_proba[:, 1] if self.num_classes == 2 else y_proba,
                        multi_class='ovr' if self.num_classes > 2 else 'raise'
                    )
            except ValueError:
                auc = 0.0

        # Expected Calibration Error
        ece = None
        if y_proba is not None:
            ece = self._compute_ece(y_true, y_proba)

        # Average confidence
        avg_conf = None
        if confidence is not None:
            avg_conf = float(np.mean(confidence))

        return EvaluationResults(
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1_score=f1,
            auc_roc=auc,
            balanced_accuracy=bal_acc,
            mcc=mcc,
            confusion_matrix=cm,
            ece=ece,
            avg_confidence=avg_conf
        )

    def _compute_ece(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """
        Compute Expected Calibration Error.

        ECE measures how well the predicted probabilities are calibrated.
        A well-calibrated model should have ECE close to 0.

        Args:
            y_true: Ground truth labels
            y_proba: Prediction probabilities
            n_bins: Number of bins for calibration

        Returns:
            ECE value
        """
        if len(y_proba.shape) > 1 and y_proba.shape[1] > 1:
            # Get probability of predicted class
            y_pred = np.argmax(y_proba, axis=1)
            confidences = np.max(y_proba, axis=1)
        else:
            confidences = y_proba.flatten()
            y_pred = (confidences > 0.5).astype(int)

        accuracies = (y_pred == y_true)

        # Bin the confidences
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0

        for i in range(n_bins):
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
            prop_in_bin = np.mean(in_bin)

            if prop_in_bin > 0:
                accuracy_in_bin = np.mean(accuracies[in_bin])
                avg_confidence_in_bin = np.mean(confidences[in_bin])
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece

    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> str:
        """
        Get detailed classification report.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            target_names: Names for each class

        Returns:
            Classification report string
        """
        if target_names is None:
            target_names = [f'Class {i}' for i in range(self.num_classes)]

        return classification_report(y_true, y_pred, target_names=target_names)

    def get_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get ROC curve data.

        Args:
            y_true: Ground truth labels
            y_proba: Prediction probabilities

        Returns:
            Tuple of (fpr, tpr, thresholds)
        """
        if len(y_proba.shape) > 1 and y_proba.shape[1] > 1:
            y_proba = y_proba[:, 1]

        return roc_curve(y_true, y_proba.flatten())

    def get_pr_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get Precision-Recall curve data.

        Args:
            y_true: Ground truth labels
            y_proba: Prediction probabilities

        Returns:
            Tuple of (precision, recall, thresholds)
        """
        if len(y_proba.shape) > 1 and y_proba.shape[1] > 1:
            y_proba = y_proba[:, 1]

        return precision_recall_curve(y_true, y_proba.flatten())


def aggregate_fold_results(
    fold_results: List[EvaluationResults]
) -> Dict[str, Tuple[float, float]]:
    """
    Aggregate results across multiple folds.

    Args:
        fold_results: List of EvaluationResults from each fold

    Returns:
        Dictionary with mean and std for each metric
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc',
               'balanced_accuracy', 'mcc']

    aggregated = {}
    for metric in metrics:
        values = [getattr(r, metric) for r in fold_results]
        aggregated[metric] = (np.mean(values), np.std(values))

    # ECE if available
    ece_values = [r.ece for r in fold_results if r.ece is not None]
    if ece_values:
        aggregated['ece'] = (np.mean(ece_values), np.std(ece_values))

    return aggregated


def format_results(
    results: EvaluationResults,
    prefix: str = ''
) -> str:
    """
    Format evaluation results as a string.

    Args:
        results: Evaluation results
        prefix: Prefix for each line

    Returns:
        Formatted string
    """
    lines = [
        f"{prefix}Accuracy:          {results.accuracy:.4f}",
        f"{prefix}Precision:         {results.precision:.4f}",
        f"{prefix}Recall:            {results.recall:.4f}",
        f"{prefix}F1-Score:          {results.f1_score:.4f}",
        f"{prefix}AUC-ROC:           {results.auc_roc:.4f}",
        f"{prefix}Balanced Accuracy: {results.balanced_accuracy:.4f}",
        f"{prefix}MCC:               {results.mcc:.4f}",
    ]

    if results.ece is not None:
        lines.append(f"{prefix}ECE:               {results.ece:.4f}")

    if results.avg_confidence is not None:
        lines.append(f"{prefix}Avg Confidence:    {results.avg_confidence:.4f}")

    return '\n'.join(lines)


def format_aggregated_results(
    aggregated: Dict[str, Tuple[float, float]],
    prefix: str = ''
) -> str:
    """
    Format aggregated fold results.

    Args:
        aggregated: Dictionary with (mean, std) tuples
        prefix: Prefix for each line

    Returns:
        Formatted string
    """
    metric_names = {
        'accuracy': 'Accuracy',
        'precision': 'Precision',
        'recall': 'Recall',
        'f1_score': 'F1-Score',
        'auc_roc': 'AUC-ROC',
        'balanced_accuracy': 'Balanced Accuracy',
        'mcc': 'MCC',
        'ece': 'ECE'
    }

    lines = []
    for metric, (mean, std) in aggregated.items():
        name = metric_names.get(metric, metric)
        lines.append(f"{prefix}{name:18s}: {mean:.4f} +/- {std:.4f}")

    return '\n'.join(lines)
