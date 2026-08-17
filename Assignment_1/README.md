# Assignment 1: Bayesian Classification & Gaussian Density Estimation

## Overview
This assignment focuses on designing and evaluating **Bayesian Classifiers** using **Multivariate Gaussian Density Functions** estimated via **Maximum Likelihood Estimation (MLE)**. The classifiers are evaluated on both linearly separable and non-linearly separable 2D datasets.

---

## Bayesian Classifier Formulations

Each class $C_i$ is modeled by a multivariate Gaussian distribution:
$$p(\mathbf{x} | C_i) = \frac{1}{(2\pi)^{d/2} |\boldsymbol{\Sigma}_i|^{1/2}} \exp\left(-\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu}_i)^T \boldsymbol{\Sigma}_i^{-1} (\mathbf{x} - \boldsymbol{\mu}_i)\right)$$

### Case Classifications:

1. **Case 1: Equal Covariance Matrix Across All Classes ($\boldsymbol{\Sigma}_i = \boldsymbol{\Sigma}$)**
   - Pooled covariance matrix calculated across all class samples.
   - Results in a **Linear Decision Boundary**.

2. **Case 2: Class-Specific Covariance Matrix ($\boldsymbol{\Sigma}_i$)**
   - Independent covariance matrix estimated for each individual class.
   - Results in a **Quadratic Decision Boundary**.

3. **Case 3: Naive Bayes with Equal Diagonal Covariance ($\boldsymbol{\Sigma} = \sigma^2 \mathbf{I}$)**
   - Assumes feature independence and identical variance across features and classes.
   - Minimizes Euclidean distance to class centroids.

4. **Case 4: Naive Bayes with Class-Specific Diagonal Covariance ($\boldsymbol{\Sigma}_i = \sigma_i^2 \mathbf{I}$)**
   - Assumes feature independence with class-dependent variance.

---

## Maximum Likelihood Parameter Estimation

- **Mean Vector**:
  $$\hat{\boldsymbol{\mu}}_i = \frac{1}{N_i} \sum_{\mathbf{x} \in C_i} \mathbf{x}$$

- **Covariance Matrix**:
  $$\hat{\boldsymbol{\Sigma}}_i = \frac{1}{N_i} \sum_{\mathbf{x} \in C_i} (\mathbf{x} - \hat{\boldsymbol{\mu}}_i)(\mathbf{x} - \hat{\boldsymbol{\mu}}_i)^T$$

---

## Key Features & Deliverables

- Implementation of MLE parameter estimation functions (`estimateMean`, `estimateCovariance`, `computeLikelihood`).
- Decision region visualization and boundary plotting for all 4 cases.
- Confusion Matrix and Accuracy evaluation on test dataset (`dev.txt`).
- Comparative analysis between Linearly and Non-Linearly separable datasets.

---

## Files Included
- [`assignment1.ipynb`](assignment1.ipynb): Complete Jupyter Notebook with code, plots, and evaluation metrics.
