# Pattern Recognition & Machine Learning (PRML) Assignments

This repository contains implementations, experimental analyses, and reports for the **Pattern Recognition and Machine Learning (PRML)** course assignments.

---

## Repository Structure

```
.
├── Assignment_1/
│   ├── README.md              # Detailed documentation for Assignment 1
│   └── assignment1.ipynb      # Bayesian Classifiers & Gaussian Estimation
├── Assignment_2/
│   ├── README.md              # Detailed documentation for Assignment 2
│   ├── assignment2.ipynb      # PCA implementation & word embedding visualization
│   └── assignment2.py         # Standalone Python script for Assignment 2
├── Assignment_3/
│   ├── README.md              # Detailed documentation for Assignment 3
│   ├── assignment3.ipynb      # Regularized Polynomial Regression & Bias-Variance
│   └── assignment3.py         # Standalone Python script for Assignment 3
└── README.md                  # Master repository index
```

---

## Summary of Assignments

### [Assignment 1: Bayesian Classification & Gaussian Density Estimation](Assignment_1/README.md)
- **Topics**: Multivariate Gaussian Classifiers, Maximum Likelihood Estimation (MLE), Decision Boundaries.
- **Key Highlights**:
  - Implemented 4 covariance cases (Pooled Covariance, Class-specific Covariance, Naive Bayes equal variance, Naive Bayes class-specific variance).
  - Evaluated on linearly and non-linearly separable datasets.

### [Assignment 2: Principal Component Analysis (PCA) & Dimensionality Reduction](Assignment_2/README.md)
- **Topics**: PCA from scratch, Data Reconstruction Error (MSE), LLM Embeddings.
- **Key Highlights**:
  - PCA implementation using covariance matrix and eigenvalue decomposition.
  - Variance analysis ($90\%$ cumulative variance threshold).
  - Image reconstruction across dimensions $M \in \{2, 4, 8, 16\}$.
  - 2D visualization of 768-dimensional BERT word embeddings demonstrating semantic clustering.

### [Assignment 3: Regularized Polynomial Regression & Bias-Variance Tradeoff](Assignment_3/README.md)
- **Topics**: Ridge Regression, 5-Fold Cross-Validation, Bias-Variance Tradeoff.
- **Key Highlights**:
  - Closed-form regularized polynomial regression ($d=24$).
  - 5-Fold Cross-Validation across 13 values of regularization parameter $\lambda \in [10^{-15}, 10^{15}]$.
  - Learning curves (MSE vs. $\log_{10} \lambda$) identifying high bias, high variance, and optimal generalization models.

---

## Dependencies & Environment Setup

- **Python**: 3.x
- **Core Libraries**:
  - `numpy`
  - `matplotlib`
  - `scikit-learn` (for data preprocessing / evaluation utilities)

Install required dependencies via pip:
```bash
pip install numpy matplotlib scikit-learn jupyter
```
