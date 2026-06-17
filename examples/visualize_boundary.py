"""
examples/visualize_boundary.py

Train a model and render a 2×4 grid of decision boundaries for all 8 problems.

    python examples/visualize_boundary.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from neuralnet.model import MLP
from training.data import generate_problem, prepare_data

CONFIGS = {
    1: dict(layer_sizes=[2, 1],         activation="sigmoid",    lr=0.05,  epochs=300),
    2: dict(layer_sizes=[2, 4, 1],      activation="relu",       lr=0.01,  epochs=600),
    3: dict(layer_sizes=[2, 8, 4, 1],   activation="relu",       lr=0.01,  epochs=800),
    4: dict(layer_sizes=[2, 16, 8, 1],  activation="tanh",       lr=0.01,  epochs=1000),
    5: dict(layer_sizes=[2, 10, 6, 1],  activation="relu",       lr=0.01,  epochs=800),
    6: dict(layer_sizes=[2, 1],         activation="sigmoid",    lr=0.05,  epochs=300),
    7: dict(layer_sizes=[2, 32, 16, 1], activation="relu",       lr=0.005, epochs=1200),
    8: dict(layer_sizes=[2, 4, 1],      activation="leaky_relu", lr=0.01,  epochs=500),
}


def plot_all():
    fig = plt.figure(figsize=(18, 9))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.4, wspace=0.3)

    for idx, (pid, cfg) in enumerate(CONFIGS.items()):
        X_raw, y_raw, title = generate_problem(pid, n=300, seed=42)
        X_train, y_train, _, _ = prepare_data(X_raw, y_raw, seed=42)

        model = MLP(
            layer_sizes=cfg["layer_sizes"],
            activation=cfg["activation"],
            learning_rate=cfg["lr"],
            seed=42,
        )
        model.train(X_train, y_train, epochs=cfg["epochs"],
                    batch_size=32, print_every=cfg["epochs"], verbose=False)

        # Build grid
        x_min, x_max = X_raw[:, 0].min() - 0.5, X_raw[:, 0].max() + 0.5
        y_min, y_max = X_raw[:, 1].min() - 0.5, X_raw[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                              np.linspace(y_min, y_max, 200))
        X_mean, X_std = X_raw.mean(0), X_raw.std(0) + 1e-8
        grid_norm = ((np.c_[xx.ravel(), yy.ravel()] - X_mean) / X_std).T
        Z = model.forward(grid_norm).reshape(xx.shape)

        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        ax.contourf(xx, yy, Z, levels=[0, 0.5, 1],
                    colors=["#FF6B6B", "#6B9FFF"], alpha=0.65)
        ax.scatter(X_raw[y_raw == 0, 0], X_raw[y_raw == 0, 1],
                   c="#D62828", edgecolors="k", linewidths=0.3, s=15, label="O")
        ax.scatter(X_raw[y_raw == 1, 0], X_raw[y_raw == 1, 1],
                   c="#023E8A", edgecolors="k", linewidths=0.3, s=15, label="X")
        ax.set_title(f"P{pid}: {title}\n({model.num_parameters} params)", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("NumpyNet — Decision Boundaries (All 8 Problems)", fontsize=14, y=1.01)
    os.makedirs("assets", exist_ok=True)
    out = "assets/decision_boundary_all.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")
    plt.show()


if __name__ == "__main__":
    plot_all()
