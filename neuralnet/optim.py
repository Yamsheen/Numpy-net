"""
Gradient-descent optimizers.

Currently implements vanilla SGD (with optional momentum).
Additional optimizers (Adam, RMSProp) can be added here.
"""

import numpy as np
from typing import List


class SGD:
    """
    Mini-batch Stochastic Gradient Descent with optional momentum.

    Args:
        learning_rate: Step size for parameter updates.
        momentum: Momentum coefficient (0 = no momentum).
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        self.lr = learning_rate
        self.momentum = momentum
        self._velocity_W: List[np.ndarray] = []
        self._velocity_b: List[np.ndarray] = []

    def _init_velocity(self, weights, biases):
        if not self._velocity_W:
            self._velocity_W = [np.zeros_like(W) for W in weights]
            self._velocity_b = [np.zeros_like(b) for b in biases]

    def step(
        self,
        weights: List[np.ndarray],
        biases: List[np.ndarray],
        dW: List[np.ndarray],
        db: List[np.ndarray],
    ) -> None:
        """Update weights and biases in-place."""
        self._init_velocity(weights, biases)
        for i in range(len(weights)):
            self._velocity_W[i] = self.momentum * self._velocity_W[i] - self.lr * dW[i]
            self._velocity_b[i] = self.momentum * self._velocity_b[i] - self.lr * db[i]
            weights[i] += self._velocity_W[i]
            biases[i] += self._velocity_b[i]
