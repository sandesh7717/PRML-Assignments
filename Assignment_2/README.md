# Assignment 2: Principal Component Analysis (PCA) & Dimensionality Reduction

## Overview
This assignment explores **Principal Component Analysis (PCA)** implemented from scratch for dimensionality reduction, data reconstruction, and feature visualization on high-dimensional datasets.

---

## Tasks & Methodology

### Task 6a: PCA Implementation & Variance Analysis
- Implemented covariance calculation (`compute_cov`) and eigenvalue decomposition using `np.linalg.eigh`.
- Evaluated on an $8 \times 8$ image dataset (1797 samples, 64 features).
- Plotted the **Cumulative Percentage Variance Explained** vs. Number of Principal Components.
- Determined the **minimum number of PCs** required to capture $\ge 90\%$ of total dataset variance.

### Task 6b: Image Reconstruction & MSE Analysis
- Reconstructed original image vectors using $M \in \{2, 4, 8, 16\}$ principal components:
  $$\hat{\mathbf{X}} = \mathbf{Z}_M \mathbf{W}_M^T + \boldsymbol{\mu}$$
- Computed Mean Squared Error (MSE) between original and reconstructed images:
  $$\text{MSE} = \frac{1}{N \cdot D} \sum_{i=1}^N \sum_{j=1}^D (X_{ij} - \hat{X}_{ij})^2$$
- Analyzed the trade-off between dimensionality reduction and reconstruction fidelity.

### Task 6c: LLM Word Embedding Visualization (BERT)
- Applied PCA to 768-dimensional BERT word embeddings for 10 target words.
- Projected embeddings into 2D space ($M = 2$) and reported percentage variation captured by PC1 and PC2.
- Visualized semantic relationships, observing that semantically related words cluster together in the reduced 2D feature space.

---

## Key Functions Implemented
- `perform_PCA(Data, M)`: Computes mean-centered data projection onto top $M$ eigenvectors.
- `reconstruct_data(dimreduced_D, selPCs, mean)`: Reconstructs original dimensions from reduced subspace.
- `plot_cumulative_percent_variance(explained_variances)`: Visualizes variance threshold.
- `compute_mse(original, reconstructed)`: Calculates reconstruction error.

---

## Files Included
- [`assignment2.ipynb`](assignment2.ipynb): Interactive Jupyter Notebook with plots and visualizations.
- [`assignment2.py`](assignment2.py): Standalone Python script executable.
