"""
examples/demo_train.py

Quick end-to-end demonstration: trains on all 8 datasets and prints results.

    python examples/demo_train.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from neuralnet.model import MLP
from training.data import generate_problem, prepare_data
from training.metrics import classification_report

CONFIGS = {
    1: dict(layer_sizes=[2, 1],         activation="sigmoid",   lr=0.05,  epochs=300),
    2: dict(layer_sizes=[2, 4, 1],      activation="relu",      lr=0.01,  epochs=600),
    3: dict(layer_sizes=[2, 8, 4, 1],   activation="relu",      lr=0.01,  epochs=800),
    4: dict(layer_sizes=[2, 16, 8, 1],  activation="tanh",      lr=0.01,  epochs=1000),
    5: dict(layer_sizes=[2, 10, 6, 1],  activation="relu",      lr=0.01,  epochs=800),
    6: dict(layer_sizes=[2, 1],         activation="sigmoid",   lr=0.05,  epochs=300),
    7: dict(layer_sizes=[2, 32, 16, 1], activation="relu",      lr=0.005, epochs=1200),
    8: dict(layer_sizes=[2, 4, 1],      activation="leaky_relu",lr=0.01,  epochs=500),
}


def run_all():
    results = {}
    for pid, cfg in CONFIGS.items():
        X_raw, y_raw, title = generate_problem(pid, n=300, seed=42)
        X_train, y_train, X_test, y_test = prepare_data(X_raw, y_raw, seed=42)

        model = MLP(
            layer_sizes=cfg["layer_sizes"],
            activation=cfg["activation"],
            learning_rate=cfg["lr"],
            seed=42,
        )
        model.train(X_train, y_train, epochs=cfg["epochs"], batch_size=32,
                    print_every=cfg["epochs"], verbose=False)

        y_pred = model.forward(X_test)
        from training.metrics import accuracy, f1_score
        acc = accuracy(y_test, y_pred)
        f1  = f1_score(y_test, y_pred)
        results[pid] = (title, model.num_parameters, acc, f1)

    print("\n" + "=" * 65)
    print(f"  {'Problem':<10} {'Dataset':<22} {'Params':>6} {'Acc':>7} {'F1':>7}")
    print("=" * 65)
    for pid, (title, params, acc, f1) in results.items():
        print(f"  {pid:<10} {title:<22} {params:>6} {acc:>7.2%} {f1:>7.3f}")
    print("=" * 65)


if __name__ == "__main__":
    run_all()
