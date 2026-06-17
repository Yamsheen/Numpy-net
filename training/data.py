"""
Dataset generation and preprocessing utilities.

Provides eight synthetic 2-D binary classification problems that
test different aspects of a classifier (linear separability, XOR,
spirals, moons, etc.).
"""

import numpy as np
from typing import Tuple


# --------------------------------------------------------------------------- #
# Dataset generators
# --------------------------------------------------------------------------- #

def _linear(n: int = 300, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y, "Linear Separation"


def _circular(n: int = 300, seed: int = 1) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    r = rng.uniform(0, 3, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    X = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    y = (r < 1.5).astype(int)
    return X, y, "Circular Boundary"


def _xor(n: int = 400, seed: int = 2) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    noise = rng.standard_normal((n, 2)) * 0.15
    return X + noise, y, "XOR Pattern"


def _spiral(n: int = 200, seed: int = 3) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    k = n // 2
    points, labels = [], []
    for cls in range(2):
        t = np.linspace(0, 4 * np.pi, k)
        r = t / (4 * np.pi)
        angle = t + cls * np.pi
        noise = rng.standard_normal((k, 2)) * 0.1
        points.append(
            np.column_stack([r * np.cos(angle), r * np.sin(angle)]) + noise
        )
        labels.append(np.full(k, cls, dtype=int))
    return np.vstack(points), np.concatenate(labels), "Spiral Pattern"


def _moons(n: int = 300, seed: int = 4) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    k = n // 2
    t = np.linspace(0, np.pi, k)
    top = np.column_stack([np.cos(t), np.sin(t)])
    bottom = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    X = np.vstack([top, bottom]) + rng.standard_normal((n, 2)) * 0.1
    y = np.array([0] * k + [1] * k)
    return X, y, "Moon Pattern"


def _gaussian_mixture(n: int = 300, seed: int = 5) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    centers = [(-1.5, -1.5), (1.5, 1.5), (-1.5, 1.5), (1.5, -1.5)]
    points, labels = [], []
    k = n // len(centers)
    for i, (cx, cy) in enumerate(centers):
        pts = rng.standard_normal((k, 2)) * 0.5 + [cx, cy]
        points.append(pts)
        labels.append(np.full(k, i % 2))
    return np.vstack(points), np.concatenate(labels).astype(int), "Gaussian Mixture"


def _checkerboard(n: int = 400, seed: int = 6) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 2))
    y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2 == 0).astype(int)
    return X, y, "Checkerboard"


def _high_noise(n: int = 300, seed: int = 7) -> Tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 2))
    y = (X[:, 0] > 0).astype(int)
    # Flip ~40 % of labels
    flip = rng.random(n) < 0.4
    y[flip] = 1 - y[flip]
    return X, y, "High Noise"


_GENERATORS = {
    1: _linear,
    2: _circular,
    3: _xor,
    4: _spiral,
    5: _moons,
    6: _gaussian_mixture,
    7: _checkerboard,
    8: _high_noise,
}


def generate_problem(
    problem_id: int, n: int = 300, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Generate a synthetic binary-classification dataset.

    Args:
        problem_id: Integer 1–8 selecting the dataset type.
        n:          Number of samples.
        seed:       Random seed.

    Returns:
        Tuple ``(X, y, title)`` where:
        - ``X`` has shape ``(n, 2)``
        - ``y`` has shape ``(n,)`` with values 0 or 1
        - ``title`` is a human-readable dataset name.
    """
    if problem_id not in _GENERATORS:
        raise ValueError(f"problem_id must be 1–8, got {problem_id}.")
    return _GENERATORS[problem_id](n=n, seed=seed)


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

def prepare_data(
    X: np.ndarray,
    y: np.ndarray,
    test_split: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalise features and split into train / test sets.

    Returns arrays in *column-major* format ``(features, samples)``
    as expected by :class:`~neuralnet.model.MLP`.

    Args:
        X:          Raw features, shape ``(n_samples, 2)``.
        y:          Labels, shape ``(n_samples,)``.
        test_split: Fraction reserved for testing.
        seed:       RNG seed.

    Returns:
        ``(X_train, y_train, X_test, y_test)`` each column-major.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    split = int(n * (1 - test_split))

    X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    X_tr = X_norm[perm[:split]].T
    y_tr = y[perm[:split]].reshape(1, -1)
    X_te = X_norm[perm[split:]].T
    y_te = y[perm[split:]].reshape(1, -1)

    return X_tr, y_tr, X_te, y_te
