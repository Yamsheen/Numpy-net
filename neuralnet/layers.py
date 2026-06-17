"""
Dense (fully-connected) layer with configurable weight initialization.
"""

import numpy as np
from typing import Optional


class DenseLayer:
    """
    A single fully-connected layer.

    Args:
        input_size:  Number of input features.
        output_size: Number of neurons.
        activation:  Name of activation used *after* this layer
                     (controls weight init strategy).
        seed:        Optional RNG seed for reproducibility.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        activation: str = "relu",
        seed: Optional[int] = None,
    ):
        rng = np.random.default_rng(seed)

        # He init for ReLU family, Xavier for sigmoid / tanh
        if activation in ("relu", "leaky_relu"):
            scale = np.sqrt(2.0 / input_size)
        else:
            scale = np.sqrt(1.0 / input_size)

        self.W: np.ndarray = rng.standard_normal((output_size, input_size)) * scale
        self.b: np.ndarray = np.zeros((output_size, 1))

    @property
    def num_parameters(self) -> int:
        return self.W.size + self.b.size

    def forward(self, A_prev: np.ndarray) -> np.ndarray:
        """Linear transform: Z = W @ A_prev + b."""
        return self.W @ A_prev + self.b

    def __repr__(self) -> str:
        return (
            f"DenseLayer(in={self.W.shape[1]}, out={self.W.shape[0]}, "
            f"params={self.num_parameters})"
        )
