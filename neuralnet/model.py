"""
Multi-Layer Perceptron — pure NumPy implementation.

Features
--------
* Configurable depth and width via ``layer_sizes``
* He / Xavier weight initialisation (chosen automatically per activation)
* Sigmoid output for binary classification
* Numerically stable binary cross-entropy loss
* Mini-batch gradient descent with momentum (via SGD optimizer)
* Save / load weights as .npy archives
"""

import numpy as np
from typing import List, Optional, Tuple
import logging

from neuralnet.layers import DenseLayer
from neuralnet.activations import apply as act_apply, derivative as act_deriv, sigmoid
from neuralnet.loss import binary_cross_entropy
from neuralnet.optim import SGD

logger = logging.getLogger(__name__)


class MLP:
    """
    Feedforward neural network for binary classification.

    Args:
        layer_sizes:   List of layer widths including input and output,
                       e.g. ``[2, 32, 16, 1]``.
        activation:    Hidden-layer activation: ``relu``, ``leaky_relu``,
                       ``sigmoid``, or ``tanh``.
        learning_rate: SGD step size.
        momentum:      SGD momentum (0 = plain SGD).
        alpha:         Negative slope for Leaky ReLU.
        seed:          RNG seed for weight initialisation.
    """

    def __init__(
        self,
        layer_sizes: List[int],
        activation: str = "relu",
        learning_rate: float = 0.01,
        momentum: float = 0.0,
        alpha: float = 0.01,
        seed: Optional[int] = None,
    ):
        if len(layer_sizes) < 2:
            raise ValueError("Need at least input + output layer.")

        self.layer_sizes = layer_sizes
        self.activation = activation
        self.alpha = alpha

        # Build layers
        self._layers: List[DenseLayer] = [
            DenseLayer(layer_sizes[i], layer_sizes[i + 1], activation, seed)
            for i in range(len(layer_sizes) - 1)
        ]

        self._optimizer = SGD(learning_rate, momentum)

        # Cache filled during forward pass
        self._inputs: List[np.ndarray] = []
        self._pre_activations: List[np.ndarray] = []

    # ---------------------------------------------------------------------- #
    # Properties
    # ---------------------------------------------------------------------- #

    @property
    def weights(self) -> List[np.ndarray]:
        return [l.W for l in self._layers]

    @property
    def biases(self) -> List[np.ndarray]:
        return [l.b for l in self._layers]

    @property
    def num_parameters(self) -> int:
        return sum(l.num_parameters for l in self._layers)

    # ---------------------------------------------------------------------- #
    # Forward pass
    # ---------------------------------------------------------------------- #

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass.

        Args:
            X: Input array of shape ``(n_features, n_samples)``
               *or* ``(n_samples, n_features)`` — the method auto-transposes
               when the first dimension matches ``layer_sizes[0]``.

        Returns:
            Predictions of shape ``(1, n_samples)``.
        """
        # Accept both (features, samples) and (samples, features)
        if X.ndim == 2 and X.shape[0] != self.layer_sizes[0]:
            X = X.T

        self._inputs.clear()
        self._pre_activations.clear()

        A = X
        for i, layer in enumerate(self._layers):
            self._inputs.append(A)
            Z = layer.forward(A)
            self._pre_activations.append(Z)

            is_output = i == len(self._layers) - 1
            if is_output:
                A = sigmoid(Z)
            else:
                A = act_apply(self.activation, Z, self.alpha)

        return A

    # ---------------------------------------------------------------------- #
    # Backward pass
    # ---------------------------------------------------------------------- #

    def backward(self, y: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Backpropagation.

        Args:
            y: True labels, shape ``(1, n_samples)``.

        Returns:
            Tuple ``(dW, db)`` — gradient lists matching ``self._layers``.
        """
        m = y.shape[1]
        n_layers = len(self._layers)
        dW = [np.zeros_like(l.W) for l in self._layers]
        db = [np.zeros_like(l.b) for l in self._layers]

        # Output layer gradient (sigmoid + BCE simplifies to A - y)
        dZ = self._pre_activations[-1]  # will be overwritten below
        A_out = sigmoid(self._pre_activations[-1])
        dZ = A_out - y

        dW[-1] = (dZ @ self._inputs[-1].T) / m
        db[-1] = np.sum(dZ, axis=1, keepdims=True) / m

        # Hidden layers
        for l in range(n_layers - 2, -1, -1):
            dA = self._layers[l + 1].W.T @ dZ
            dZ = dA * act_deriv(self.activation, self._pre_activations[l], self.alpha)
            dW[l] = (dZ @ self._inputs[l].T) / m
            db[l] = np.sum(dZ, axis=1, keepdims=True) / m

        return dW, db

    # ---------------------------------------------------------------------- #
    # Metrics
    # ---------------------------------------------------------------------- #

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return binary_cross_entropy(y_true, y_pred)

    def compute_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        predictions = (y_pred >= 0.5).astype(int)
        return float(np.mean(predictions == y_true))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary class predictions (0 or 1)."""
        probs = self.forward(X)
        return (probs >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of class 1."""
        return self.forward(X)

    # ---------------------------------------------------------------------- #
    # Training loop
    # ---------------------------------------------------------------------- #

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        print_every: int = 10,
        verbose: bool = True,
    ) -> dict:
        """
        Mini-batch gradient descent training loop.

        Args:
            X:           Features, shape ``(n_features, n_samples)``.
            y:           Labels, shape ``(1, n_samples)``.
            epochs:      Number of full passes over the data.
            batch_size:  Samples per mini-batch.
            print_every: Log interval (epochs).
            verbose:     Print to stdout if True.

        Returns:
            History dict with keys ``loss`` and ``accuracy``.
        """
        history: dict = {"loss": [], "accuracy": []}
        n_samples = X.shape[1]

        for epoch in range(1, epochs + 1):
            # Shuffle
            perm = np.random.permutation(n_samples)
            X_s, y_s = X[:, perm], y[:, perm]

            # Mini-batches
            for start in range(0, n_samples, batch_size):
                Xb = X_s[:, start : start + batch_size]
                yb = y_s[:, start : start + batch_size]
                self.forward(Xb)
                dW, db = self.backward(yb)
                self._optimizer.step(
                    [l.W for l in self._layers],
                    [l.b for l in self._layers],
                    dW,
                    db,
                )

            if epoch % print_every == 0 or epoch == epochs:
                y_pred = self.forward(X)
                loss = self.compute_loss(y, y_pred)
                acc = self.compute_accuracy(y, y_pred)
                history["loss"].append(loss)
                history["accuracy"].append(acc)

                if verbose:
                    logger.info(
                        "Epoch %4d/%d  |  loss: %.4f  |  accuracy: %.4f",
                        epoch,
                        epochs,
                        loss,
                        acc,
                    )
                    print(
                        f"Epoch {epoch:4d}/{epochs}  |  "
                        f"loss: {loss:.4f}  |  accuracy: {acc:.4f}"
                    )

        return history

    # ---------------------------------------------------------------------- #
    # Persistence
    # ---------------------------------------------------------------------- #

    def save(self, path: str) -> None:
        """Save weights and biases to a .npy archive."""
        arrays = {}
        for i, layer in enumerate(self._layers):
            arrays[f"W_{i}"] = layer.W
            arrays[f"b_{i}"] = layer.b
        arrays["layer_sizes"] = np.array(self.layer_sizes)
        np.savez(path, **arrays)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str, activation: str = "relu", **kwargs) -> "MLP":
        """Load model from a .npy archive produced by :meth:`save`."""
        data = np.load(path)
        layer_sizes = data["layer_sizes"].tolist()
        model = cls(layer_sizes, activation=activation, **kwargs)
        for i, layer in enumerate(model._layers):
            layer.W = data[f"W_{i}"]
            layer.b = data[f"b_{i}"]
        logger.info("Model loaded from %s", path)
        return model

    # ---------------------------------------------------------------------- #
    # Repr
    # ---------------------------------------------------------------------- #

    def __repr__(self) -> str:
        lines = [
            f"MLP(activation={self.activation}, params={self.num_parameters})"
        ]
        for i, layer in enumerate(self._layers):
            lines.append(f"  [{i}] {layer}")
        return "\n".join(lines)
