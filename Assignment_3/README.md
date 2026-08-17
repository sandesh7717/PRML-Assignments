# Assignment 3: Regularized Polynomial Regression & Bias-Variance Tradeoff

## Overview
This assignment investigates **Polynomial Regression with Quadratic (L2 / Ridge) Regularization** and standard **5-Fold Cross-Validation** to demonstrate the **Bias-Variance Tradeoff** in machine learning models.

---

## Model & Formulation

### Regularized Polynomial Regression (Ridge Regression)
For polynomial degree $d$ and regularization parameter $\lambda$, the objective function is:
$$E(\mathbf{w}) = \frac{1}{2} \sum_{i=1}^N (y_i - \mathbf{w}^T \boldsymbol{\phi}(x_i))^2 + \frac{\lambda}{2} \|\mathbf{w}\|^2$$

Closed-form solution for weight vector $\mathbf{w}$:
$$\mathbf{w} = \left(\mathbf{\Phi}^T \mathbf{\Phi} + \lambda \mathbf{I}'\right)^{-1} \mathbf{\Phi}^T \mathbf{y}$$
*(where $\mathbf{I}'$ is the identity matrix with $I'_{00} = 0$ to leave the bias term unregularized).*

---

## Experiments & Deliverables

### 1. 5-Fold Cross-Validation Sweep ($d = 24$)
Cross-validation was performed over 13 regularization parameters:
$$\lambda \in \{10^{-15}, 10^{-9}, 10^{-6}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100, 1000, 10^6, 10^9, 10^{15}\}$$

- Evaluated average Training Error and Validation Error using Mean Squared Error (MSE).

### 2. Learning Curve & Bias-Variance Tradeoff Analysis
- Plotted Training MSE vs. Validation MSE against $\log_{10}(\lambda)$.
- Identified model regimes:
  - **Highest Variance (Overfitting)**: Small $\lambda$ ($10^{-15}$) — high model complexity fitting noise.
  - **Highest Bias (Underfitting)**: Large $\lambda$ ($10^{15}$) — heavy regularization forcing weights toward zero.
  - **Best Model (Optimal Generalization)**: Moderate $\lambda$ yielding minimal validation error.

### 3. Curve Fitting Visualizations
- Plotted fitted curves $\hat{y}(x)$ against raw data points for high variance, optimal, and high bias models.

---

## Files Included
- [`assignment3.ipynb`](assignment3.ipynb): Interactive Jupyter Notebook with cross-validation tables and curves.
- [`assignment3.py`](assignment3.py): Standalone Python script executable.
