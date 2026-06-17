"""
Evaluation metrics for binary classification.
"""

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    preds = (y_pred >= threshold).astype(int)
    return float(np.mean(preds == y_true))


def precision(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    preds = (y_pred >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    return tp / (tp + fp + 1e-8)


def recall(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    preds = (y_pred >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    return tp / (tp + fn + 1e-8)


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    p = precision(y_true, y_pred, threshold)
    r = recall(y_true, y_pred, threshold)
    return 2 * p * r / (p + r + 1e-8)


def classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5
) -> str:
    lines = [
        "=" * 40,
        "  Classification Report",
        "=" * 40,
        f"  Accuracy  : {accuracy(y_true, y_pred, threshold):.4f}",
        f"  Precision : {precision(y_true, y_pred, threshold):.4f}",
        f"  Recall    : {recall(y_true, y_pred, threshold):.4f}",
        f"  F1 Score  : {f1_score(y_true, y_pred, threshold):.4f}",
        "=" * 40,
    ]
    return "\n".join(lines)
