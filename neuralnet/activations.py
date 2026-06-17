"""
Activation functions and their derivatives.

All functions operate element-wise on NumPy arrays and support
vectorized batch operations.
"""

import numpy as np


def relu(Z: np.ndarray) -> np.ndarray:
    return np.maximum(0, Z)


def relu_derivative(Z: np.ndarray) -> np.ndarray:
    return np.where(Z > 0, 1.0, 0.0)


def leaky_relu(Z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(Z > 0, Z, alpha * Z)


def leaky_relu_derivative(Z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(Z > 0, 1.0, alpha)


def sigmoid(Z: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid
    return np.where(
        Z >= 0,
        1 / (1 + np.exp(-Z)),
        np.exp(Z) / (1 + np.exp(Z)),
    )


def sigmoid_derivative(Z: np.ndarray) -> np.ndarray:
    s = sigmoid(Z)
    return s * (1 - s)


def tanh(Z: np.ndarray) -> np.ndarray:
    return np.tanh(Z)


def tanh_derivative(Z: np.ndarray) -> np.ndarray:
    return 1 - np.tanh(Z) ** 2


# --------------------------------------------------------------------------- #
# Dispatch helpers
# --------------------------------------------------------------------------- #

_FORWARD = {
    "relu": relu,
    "leaky_relu": leaky_relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
}

_DERIVATIVE = {
    "relu": relu_derivative,
    "leaky_relu": leaky_relu_derivative,
    "sigmoid": sigmoid_derivative,
    "tanh": tanh_derivative,
}

SUPPORTED = list(_FORWARD.keys())


def apply(name: str, Z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Apply activation function by name."""
    if name not in _FORWARD:
        raise ValueError(f"Unknown activation '{name}'. Choose from {SUPPORTED}.")
    if name == "leaky_relu":
        return leaky_relu(Z, alpha)
    return _FORWARD[name](Z)


def derivative(name: str, Z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Return element-wise derivative of activation by name."""
    if name not in _DERIVATIVE:
        raise ValueError(f"Unknown activation '{name}'. Choose from {SUPPORTED}.")
    if name == "leaky_relu":
        return leaky_relu_derivative(Z, alpha)
    return _DERIVATIVE[name](Z)
