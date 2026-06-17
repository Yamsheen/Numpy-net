"""
train.py — entry-point for training NumpyNet on any of the 8 built-in datasets.

Usage
-----
    python training/train.py --problem 3 --activation relu --epochs 500
    python training/train.py --problem 4 --activation tanh --lr 0.01 --save
"""

import argparse
import logging
import os
import sys

import numpy as np

# Make the package importable when run from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralnet.model import MLP
from training.data import generate_problem, prepare_data
from training.metrics import classification_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Sensible default architectures per problem
_DEFAULT_CONFIGS = {
    1: dict(layer_sizes=[2, 1],         activation="sigmoid", lr=0.05,  epochs=300),
    2: dict(layer_sizes=[2, 4, 1],      activation="relu",    lr=0.01,  epochs=800),
    3: dict(layer_sizes=[2, 8, 4, 1],   activation="relu",    lr=0.01,  epochs=800),
    4: dict(layer_sizes=[2, 16, 8, 1],  activation="tanh",    lr=0.01,  epochs=1000),
    5: dict(layer_sizes=[2, 10, 6, 1],  activation="relu",    lr=0.01,  epochs=800),
    6: dict(layer_sizes=[2, 1],         activation="sigmoid", lr=0.05,  epochs=300),
    7: dict(layer_sizes=[2, 32, 16, 1], activation="relu",    lr=0.005, epochs=1500),
    8: dict(layer_sizes=[2, 4, 1],      activation="relu",    lr=0.01,  epochs=500),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train NumpyNet MLP")
    p.add_argument("--problem",    type=int,   default=3,    help="Dataset ID 1–8")
    p.add_argument("--activation", type=str,   default=None, help="relu|leaky_relu|sigmoid|tanh")
    p.add_argument("--layers",     type=int,   nargs="+",    default=None,
                   help="Layer sizes e.g. --layers 2 16 8 1")
    p.add_argument("--lr",         type=float, default=None, help="Learning rate")
    p.add_argument("--epochs",     type=int,   default=None, help="Training epochs")
    p.add_argument("--batch-size", type=int,   default=32,   help="Mini-batch size")
    p.add_argument("--momentum",   type=float, default=0.0,  help="SGD momentum")
    p.add_argument("--seed",       type=int,   default=42,   help="RNG seed")
    p.add_argument("--save",       action="store_true",      help="Save model to models/")
    p.add_argument("--no-plot",    action="store_true",      help="Skip boundary plot")
    return p.parse_args()


def train(args: argparse.Namespace) -> MLP:
    cfg = _DEFAULT_CONFIGS.get(args.problem, _DEFAULT_CONFIGS[3])

    layer_sizes = args.layers      or cfg["layer_sizes"]
    activation  = args.activation  or cfg["activation"]
    lr          = args.lr          or cfg["lr"]
    epochs      = args.epochs      or cfg["epochs"]

    logger.info("Loading problem %d …", args.problem)
    X_raw, y_raw, title = generate_problem(args.problem, seed=args.seed)
    X_train, y_train, X_test, y_test = prepare_data(X_raw, y_raw, seed=args.seed)

    logger.info("Dataset : %s  (%d train / %d test)", title, X_train.shape[1], X_test.shape[1])

    model = MLP(
        layer_sizes=layer_sizes,
        activation=activation,
        learning_rate=lr,
        momentum=args.momentum,
        seed=args.seed,
    )

    logger.info("Architecture:\n%s", model)
    logger.info("Total parameters: %d", model.num_parameters)

    model.train(
        X_train, y_train,
        epochs=epochs,
        batch_size=args.batch_size,
        print_every=max(1, epochs // 10),
    )

    y_pred_test = model.forward(X_test)
    print("\n" + classification_report(y_test, y_pred_test))

    if args.save:
        os.makedirs("models", exist_ok=True)
        path = f"models/problem_{args.problem}.npz"
        model.save(path)

    if not args.no_plot:
        _plot(model, X_raw, y_raw, title)

    return model


def _plot(model: MLP, X_raw: np.ndarray, y_raw: np.ndarray, title: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available — skipping plot.")
        return

    from neuralnet.activations import sigmoid

    x_min, x_max = X_raw[:, 0].min() - 0.5, X_raw[:, 0].max() + 0.5
    y_min, y_max = X_raw[:, 1].min() - 0.5, X_raw[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    # Normalise grid the same way training data was normalised
    X_mean, X_std = X_raw.mean(0), X_raw.std(0) + 1e-8
    grid_norm = ((grid - X_mean) / X_std).T

    Z = model.forward(grid_norm).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=["#FF6B6B", "#6B9FFF"], alpha=0.7)
    ax.scatter(X_raw[y_raw == 0, 0], X_raw[y_raw == 0, 1],
               c="#D62828", edgecolors="k", linewidths=0.5, label="Class 0", s=30)
    ax.scatter(X_raw[y_raw == 1, 0], X_raw[y_raw == 1, 1],
               c="#003049", edgecolors="k", linewidths=0.5, label="Class 1", s=30)
    ax.set_title(title, fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"assets/decision_boundary_p{title[:3].strip()}.png", dpi=150)
    plt.show()
    logger.info("Decision boundary saved to assets/")


if __name__ == "__main__":
    args = parse_args()
    train(args)
