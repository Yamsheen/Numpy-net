"""
Loss functions for binary classification.
"""

import numpy as np


_EPSILON = 1e-15  # numerical stability clamp


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Binary cross-entropy loss.

    Args:
        y_true: Ground-truth labels, shape (1, N).
        y_pred: Model probabilities, shape (1, N).

    Returns:
        Scalar loss value.
    """
    y_pred = np.clip(y_pred, _EPSILON, 1 - _EPSILON)
    return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))


def binary_cross_entropy_gradient(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Gradient of BCE w.r.t. the sigmoid output (pre-computed for efficiency).

    For the output layer the gradient simplifies to (A_L - y).
    """
    return y_pred - y_true
