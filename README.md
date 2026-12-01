# Linear Regression from Scratch

[![Code Check](https://github.com/summit00/linear_regression_from_scratch/actions/workflows/code_quality.yml/badge.svg)](https://github.com/summit00/linear_regression_from_scratch/actions/workflows/code_quality.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A clean, from-scratch Python implementation of univariate linear regression trained via vectorized batch gradient descent. Built with NumPy, strictly type-checked, and supporting multiple loss functions (**MSE**, **MAE**, and **Huber**).

---

## Features

- **Multiple Loss Functions**: Train with Mean Squared Error (`mse`), Mean Absolute Error (`mae`), or Huber loss (`huber`) with a configurable threshold $\delta$.
- **Vectorized Batch Gradient Descent**: Implemented directly with NumPy for clarity and efficiency.
- **Familiar Estimator API**: Provides `fit(x, y)`, `predict(x)`, and `score(x, y)` ($R^2$), along with per-epoch `loss_history` tracking for convergence analysis.
- **Automated Quality Checks**: Strictly typed with `mypy`, linted with `ruff` and `pylint`, and verified with `pytest` (≥95% test coverage enforced in CI).

---

## Project Structure

```text
linear_regression_from_scratch/
├── source/
│   ├── __init__.py
│   └── linear_regression.py       # LinearRegressionGD implementation
├── tests/
│   ├── __init__.py
│   └── test_linear_reg.py         # Unit tests for losses, convergence, and edge cases
├── .github/
│   └── workflows/
│       └── code_quality.yml       # CI pipeline (ruff, pylint, mypy, pytest)
├── pyproject.toml                 # Project metadata, dependencies, and tool configs
├── uv.lock                        # Locked dependency versions
└── LICENSE                        # MIT License
```

---

## Getting Started

### Prerequisites

- Python **3.9+**
- [`uv`](https://docs.astral.sh/uv/) package manager

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/summit00/linear_regression_from_scratch.git
   cd linear_regression_from_scratch
   ```

2. Install `uv` (if not already installed):

   ```bash
   pip install uv
   ```

3. Install dependencies:

   ```bash
   uv sync
   ```

---

## Usage

```python
import numpy as np
from source.linear_regression import LinearRegressionGD

# Generate sample linear data: y = 2x + 1
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = 2.0 * x + 1.0

# Initialize and train the model
model = LinearRegressionGD(lr=0.01, epochs=1000, loss="mse", verbose=False)
model.fit(x, y)

# Make predictions and evaluate
predictions = model.predict(x)
r2 = model.score(x, y)

print(f"Learned parameters: w = {model.w:.4f}, b = {model.b:.4f}")
print(f"R² score: {r2:.4f}")
print(f"Final loss: {model.loss_history[-1]:.6f}")
```

### API Reference

#### `LinearRegressionGD(lr=0.01, epochs=1000, loss="mse", delta=1.0, verbose=False)`

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `lr` | `float` | `0.01` | Learning rate ($\alpha$) for gradient descent updates. |
| `epochs` | `int` | `1000` | Number of training iterations over the dataset. |
| `loss` | `str` | `"mse"` | Loss function to minimize: `"mse"`, `"mae"`, or `"huber"`. |
| `delta` | `float` | `1.0` | Transition threshold ($\delta$) used by the Huber loss. |
| `verbose` | `bool` | `False` | If `True`, logs training progress periodically. |

#### Key Attributes & Methods

- `w`, `b` (`float`): Learned slope and intercept after calling `fit`.
- `loss_history` (`list[float]`): Loss value recorded at each epoch.
- `fit(x, y) -> None`: Fits the model to 1D array-like inputs `x` and targets `y`.
- `predict(x) -> np.ndarray`: Returns predicted values $\hat{y} = wx + b$.
- `score(x, y) -> float`: Returns the coefficient of determination ($R^2$).

---

## Testing & Code Quality

Run the test suite and static analysis checks locally using `uv`:

```bash
# Run unit tests with coverage
uv run pytest --cov=source --cov-report=term

# Run linter and formatter checks
uv run ruff check .

# Run static analysis
uv run pylint . --ignore=.venv --rcfile=pyproject.toml

# Run type checker
uv run mypy .
```

---

## Mathematical Foundation

### Linear Model

For a single input feature $x \in \mathbb{R}$, the model predicts:

$$\hat{y} = wx + b$$

where $w$ is the weight (slope) and $b$ is the bias (intercept). The prediction error (residual) for sample $i$ is:

$$e_i = y_i - \hat{y}_i = y_i - (wx_i + b)$$

---

### Loss Functions & Gradients

The parameters $w$ and $b$ are learned by minimizing a chosen loss function $J(w, b)$ over $m$ training samples.

#### 1. Mean Squared Error (MSE)

$$J_{\text{MSE}}(w, b) = \frac{1}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2$$

Using $\frac{\partial e_i}{\partial w} = -x_i$ and $\frac{\partial e_i}{\partial b} = -1$, the gradients are:

$$\frac{\partial J}{\partial w} = -\frac{2}{m} \sum_{i=1}^{m} x_i (y_i - \hat{y}_i)$$

$$\frac{\partial J}{\partial b} = -\frac{2}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)$$

#### 2. Mean Absolute Error (MAE)

$$J_{\text{MAE}}(w, b) = \frac{1}{m} \sum_{i=1}^{m} |y_i - \hat{y}_i|$$

Because $|e|$ is not differentiable at $e = 0$, we use the subgradient:

$$\frac{d}{de}|e| = \begin{cases} +1 & e > 0 \\ -1 & e < 0 \\ \text{any value in } [-1, 1] & e = 0 \end{cases}$$

Using $\text{sign}(e_i)$, the subgradients with respect to $w$ and $b$ are:

$$\frac{\partial J}{\partial w} = -\frac{1}{m} \sum_{i=1}^{m} x_i \,\text{sign}(y_i - \hat{y}_i)$$

$$\frac{\partial J}{\partial b} = -\frac{1}{m} \sum_{i=1}^{m} \text{sign}(y_i - \hat{y}_i)$$

#### 3. Huber Loss

The Huber loss combines the smoothness of MSE for small residuals with the robustness of MAE for large outliers, controlled by threshold $\delta > 0$:

$$L_\delta(e) = \begin{cases} \frac{1}{2} e^2 & \text{if } |e| \le \delta \\ \delta |e| - \frac{1}{2}\delta^2 & \text{if } |e| > \delta \end{cases}$$

$$J_{\text{Huber}}(w, b) = \frac{1}{m} \sum_{i=1}^{m} L_\delta(e_i)$$

Differentiating with respect to $\hat{y}_i$ gives:

$$\frac{dL_\delta}{d\hat{y}_i} = \begin{cases} -e_i & \text{if } |e_i| \le \delta \\ -\delta \,\text{sign}(e_i) & \text{if } |e_i| > \delta \end{cases}$$

Applying the chain rule yields the parameter gradients:

$$\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} x_i \begin{cases} -e_i & |e_i| \le \delta \\ -\delta \,\text{sign}(e_i) & |e_i| > \delta \end{cases}$$

$$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \begin{cases} -e_i & |e_i| \le \delta \\ -\delta \,\text{sign}(e_i) & |e_i| > \delta \end{cases}$$

---

### Gradient Descent Update Rule

At each epoch, parameters are updated in the opposite direction of the gradient with learning rate $\alpha$:

$$w \leftarrow w - \alpha \frac{\partial J}{\partial w}$$

$$b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
