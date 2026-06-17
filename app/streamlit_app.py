"""
app/streamlit_app.py — Interactive visualization for NumpyNet.

Launch with:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralnet.model import MLP
from training.data import generate_problem, prepare_data
from training.metrics import accuracy, f1_score
from neuralnet.loss import binary_cross_entropy

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="NumpyNet Explorer",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 NumpyNet — Pure-NumPy MLP Explorer")
st.markdown(
    "Train a neural network from scratch and watch it learn a decision boundary. "
    "No PyTorch, no TensorFlow — just NumPy."
)

# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #

st.sidebar.header("Dataset")
problem_id = st.sidebar.selectbox(
    "Problem",
    options=list(range(1, 9)),
    format_func=lambda i: {
        1: "1 — Linear",
        2: "2 — Circular",
        3: "3 — XOR",
        4: "4 — Spiral",
        5: "5 — Moons",
        6: "6 — Gaussian Mixture",
        7: "7 — Checkerboard",
        8: "8 — High Noise",
    }[i],
)
n_samples = st.sidebar.slider("Samples", 100, 800, 300, 50)

st.sidebar.header("Architecture")
hidden_str = st.sidebar.text_input("Hidden layer sizes (comma-separated)", "16, 8")
activation = st.sidebar.selectbox("Activation", ["relu", "leaky_relu", "tanh", "sigmoid"])

st.sidebar.header("Training")
lr = st.sidebar.select_slider("Learning rate", [0.001, 0.005, 0.01, 0.05, 0.1], value=0.01)
epochs = st.sidebar.slider("Epochs", 50, 2000, 500, 50)
batch_size = st.sidebar.slider("Batch size", 8, 128, 32, 8)
seed = st.sidebar.number_input("Seed", value=42, step=1)

run = st.sidebar.button("🚀 Train", use_container_width=True)

# --------------------------------------------------------------------------- #
# Parse architecture
# --------------------------------------------------------------------------- #

try:
    hidden_sizes = [int(x.strip()) for x in hidden_str.split(",") if x.strip()]
    layer_sizes = [2] + hidden_sizes + [1]
except ValueError:
    st.sidebar.error("Invalid layer sizes — use integers separated by commas.")
    st.stop()

# --------------------------------------------------------------------------- #
# Dataset preview
# --------------------------------------------------------------------------- #

col1, col2 = st.columns([1, 1])

X_raw, y_raw, title = generate_problem(problem_id, n=n_samples, seed=int(seed))

with col1:
    st.subheader(f"Dataset: {title}")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(X_raw[y_raw == 0, 0], X_raw[y_raw == 0, 1],
               c="#D62828", edgecolors="k", linewidths=0.4, label="Class 0 (O)", s=25, alpha=0.8)
    ax.scatter(X_raw[y_raw == 1, 0], X_raw[y_raw == 1, 1],
               c="#023E8A", edgecolors="k", linewidths=0.4, label="Class 1 (X)", s=25, alpha=0.8)
    ax.legend(fontsize=8)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(title)
    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

if run:
    X_train, y_train, X_test, y_test = prepare_data(X_raw, y_raw, seed=int(seed))

    model = MLP(
        layer_sizes=layer_sizes,
        activation=activation,
        learning_rate=lr,
        seed=int(seed),
    )

    st.info(f"Model: {model.num_parameters} parameters")

    progress = st.progress(0)
    loss_log, acc_log = [], []
    log_every = max(1, epochs // 50)

    for ep in range(1, epochs + 1):
        n_samp = X_train.shape[1]
        perm = np.random.default_rng(ep).permutation(n_samp)
        Xs, ys = X_train[:, perm], y_train[:, perm]
        for s in range(0, n_samp, batch_size):
            Xb, yb = Xs[:, s:s+batch_size], ys[:, s:s+batch_size]
            model.forward(Xb)
            dW, db = model.backward(yb)
            model._optimizer.step(model.weights, model.biases, dW, db)

        if ep % log_every == 0 or ep == epochs:
            yp = model.forward(X_train)
            loss_log.append(binary_cross_entropy(y_train, yp))
            acc_log.append(accuracy(y_train, yp))
            progress.progress(ep / epochs)

    progress.progress(1.0)

    # ---- Metrics ----
    y_pred_test = model.forward(X_test)
    test_acc = accuracy(y_test, y_pred_test)
    test_f1  = f1_score(y_test, y_pred_test)

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Test Accuracy", f"{test_acc:.2%}")
    mc2.metric("Test F1 Score", f"{test_f1:.3f}")
    mc3.metric("Parameters",    model.num_parameters)

    # ---- Loss / Accuracy curves ----
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
    ax1.plot(loss_log, color="#D62828")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Log step")
    ax1.set_ylabel("BCE Loss")
    ax2.plot(acc_log, color="#023E8A")
    ax2.set_title("Training Accuracy")
    ax2.set_xlabel("Log step")
    ax2.set_ylabel("Accuracy")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # ---- Decision boundary ----
    with col2:
        st.subheader("Decision Boundary")
        x_min, x_max = X_raw[:, 0].min() - 0.5, X_raw[:, 0].max() + 0.5
        y_min, y_max = X_raw[:, 1].min() - 0.5, X_raw[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250),
                             np.linspace(y_min, y_max, 250))
        grid = np.c_[xx.ravel(), yy.ravel()]
        X_mean, X_std = X_raw.mean(0), X_raw.std(0) + 1e-8
        grid_norm = ((grid - X_mean) / X_std).T
        Z = model.forward(grid_norm).reshape(xx.shape)

        fig3, ax3 = plt.subplots(figsize=(5, 4))
        ax3.contourf(xx, yy, Z, levels=[0, 0.5, 1],
                     colors=["#FF6B6B", "#6B9FFF"], alpha=0.65)
        ax3.scatter(X_raw[y_raw == 0, 0], X_raw[y_raw == 0, 1],
                    c="#D62828", edgecolors="k", linewidths=0.4, s=25, label="O")
        ax3.scatter(X_raw[y_raw == 1, 0], X_raw[y_raw == 1, 1],
                    c="#023E8A", edgecolors="k", linewidths=0.4, s=25, label="X")
        ax3.legend(fontsize=8)
        ax3.set_title(f"{title} — Boundary")
        st.pyplot(fig3)
        plt.close(fig3)

    # ---- Interactive prediction ----
    st.subheader("🔍 Interactive Prediction")
    pi1, pi2 = st.columns(2)
    px1 = pi1.number_input("x₁", value=0.0, format="%.3f")
    px2 = pi2.number_input("x₂", value=0.0, format="%.3f")

    if st.button("Predict point"):
        X_mean, X_std = X_raw.mean(0), X_raw.std(0) + 1e-8
        pt = np.array([[(px1 - X_mean[0]) / X_std[0]],
                       [(px2 - X_mean[1]) / X_std[1]]])
        prob = float(model.predict_proba(pt).ravel()[0])
        label = "X (class 1)" if prob >= 0.5 else "O (class 0)"
        st.success(f"Prediction: **{label}**  (confidence: {max(prob, 1-prob):.1%})")
else:
    with col2:
        st.info("Configure the model in the sidebar and click **Train** to begin.")
