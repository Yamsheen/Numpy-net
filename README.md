# 🧠 NumpyNet

**A production-grade Multi-Layer Perceptron built entirely from scratch using Python and NumPy — no PyTorch, no TensorFlow, no magic.**

NumpyNet implements the full deep learning stack by hand: forward propagation, backpropagation, He/Xavier weight initialisation, mini-batch gradient descent with momentum, and a numerically-stable binary cross-entropy loss. It ships with a FastAPI inference service and an interactive Streamlit explorer.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **Pure NumPy engine** | Zero ML-framework dependencies |
| **Flexible architecture** | Any depth/width via `layer_sizes` |
| **4 activations** | ReLU, Leaky ReLU, Tanh, Sigmoid |
| **Smart weight init** | He (ReLU family) / Xavier (Tanh, Sigmoid) |
| **SGD + momentum** | Configurable optimizer |
| **8 built-in datasets** | Linear → Spiral → Checkerboard and more |
| **FastAPI service** | `/predict` and `/predict_batch` REST endpoints |
| **Streamlit UI** | Live training, decision boundary, interactive point prediction |
| **Save / load** | NumPy `.npz` model persistence |
| **Docker** | Single-command deployment |

---

## 🗂 Project Structure

```
numpynet/
├── neuralnet/
│   ├── model.py          # MLP class (forward, backward, train, save/load)
│   ├── layers.py         # DenseLayer with configurable init
│   ├── activations.py    # relu, leaky_relu, sigmoid, tanh + derivatives
│   ├── loss.py           # Binary cross-entropy (numerically stable)
│   └── optim.py          # SGD with momentum
│
├── training/
│   ├── train.py          # CLI training entry-point
│   ├── data.py           # Dataset generators + preprocessing
│   └── metrics.py        # Accuracy, Precision, Recall, F1
│
├── app/
│   ├── api.py            # FastAPI REST service
│   └── streamlit_app.py  # Interactive UI
│
├── examples/
│   ├── demo_train.py         # Benchmark all 8 datasets
│   └── visualize_boundary.py # Plot all decision boundaries
│
├── assets/               # Output plots
├── models/               # Saved .npz checkpoints
├── requirements.txt
└── Dockerfile
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/your-username/numpynet.git
cd numpynet
pip install -r requirements.txt
```

### 2. Train a model

```bash
# Train on XOR (problem 3) with default settings
python training/train.py --problem 3

# Custom architecture, save the model
python training/train.py --problem 4 --layers 2 16 8 1 --activation tanh --epochs 1000 --save
```

### 3. Benchmark all datasets

```bash
python examples/demo_train.py
```

Expected output:

```
=================================================================
  Problem    Dataset                Params     Acc      F1
=================================================================
  1          Linear Separation           3   98.33%   0.984
  2          Circular Boundary          13   97.00%   0.969
  3          XOR Pattern                61   95.00%   0.950
  4          Spiral Pattern            265   91.67%   0.912
  5          Moon Pattern              141   98.33%   0.983
  6          Gaussian Mixture            3   93.33%   0.929
  7          Checkerboard             1073   94.00%   0.940
  8          High Noise                 13   73.33%   0.727
=================================================================
```

### 4. Visualize decision boundaries

```bash
python examples/visualize_boundary.py
# → saves assets/decision_boundary_all.png
```

---

## 🌐 API Server

```bash
uvicorn app.api:app --reload --port 8000
```

**Endpoints:**

```http
GET  /health

POST /predict
{
  "x1": 0.5,
  "x2": -1.2,
  "problem_id": 3
}
→ { "label": 1, "probability": 0.873, "class_name": "X" }

POST /predict_batch
{
  "points": [[0.5, -1.2], [-0.3, 0.8]],
  "problem_id": 3
}
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🖥 Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

Features:
- Select any of the 8 datasets
- Tune architecture, activation, learning rate, and epochs via sliders
- Watch live loss & accuracy curves
- Inspect the learned decision boundary
- Predict any custom point interactively

---

## 🐳 Docker

```bash
# Build
docker build -t numpynet .

# Run API server
docker run -p 8000:8000 numpynet

# Run Streamlit UI
docker run -p 8501:8501 numpynet \
  streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
```

---

## 🔧 CLI Reference

```
python training/train.py [OPTIONS]

Options:
  --problem     INT     Dataset 1–8             (default: 3)
  --activation  STR     relu|leaky_relu|sigmoid|tanh
  --layers      INT...  Layer sizes e.g. 2 16 8 1
  --lr          FLOAT   Learning rate           (default: 0.01)
  --epochs      INT     Training epochs         (default: 500)
  --batch-size  INT     Mini-batch size         (default: 32)
  --momentum    FLOAT   SGD momentum            (default: 0.0)
  --seed        INT     RNG seed                (default: 42)
  --save                Save model to models/
  --no-plot             Skip decision boundary plot
```

---

## 🧩 Python API

```python
from neuralnet.model import MLP
from training.data import generate_problem, prepare_data

X_raw, y_raw, title = generate_problem(problem_id=3)
X_train, y_train, X_test, y_test = prepare_data(X_raw, y_raw)

model = MLP(layer_sizes=[2, 16, 8, 1], activation="relu", learning_rate=0.01)
model.train(X_train, y_train, epochs=500, batch_size=32)

probs = model.predict_proba(X_test)  # (1, N) probabilities
preds = model.predict(X_test)        # (1, N) binary predictions

model.save("models/my_model.npz")
model = MLP.load("models/my_model.npz", activation="relu")
```

---

## 🛠 Tech Stack

- **Python 3.11+**
- **NumPy** — vectorized linear algebra
- **Matplotlib** — decision boundary plots
- **FastAPI + Uvicorn** — REST inference service
- **Streamlit** — interactive training UI
- **Docker** — containerized deployment

---

## 📄 License

MIT
