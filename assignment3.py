#!/usr/bin/env python
# coding: utf-8

# # General Instructions to students:
# 
# 1. There are 4 types of cells in this notebook. The cell type will be indicated within the cell.
#     1. Markdown cells with problem written in it. (DO NOT TOUCH THESE CELLS) (**Cell type: TextRead**)
#     2. Python cells with setup code for further evaluations. (DO NOT TOUCH THESE CELLS) (**Cell type: CodeRead**)
#     3. Python code cells with some template code or empty cell. (FILL CODE IN THESE CELLS BASED ON INSTRUCTIONS IN CURRENT AND PREVIOUS CELLS) (**Cell type: CodeWrite**)
#     4. Markdown cells where a written reasoning or conclusion is expected. (WRITE SENTENCES IN THESE CELLS) (**Cell type: TextWrite**)
#     
# 2. You are not allowed to insert new cells in the submitted notebook.
# 
# 3. You are not allowed to import any extra packages, unless needed.
# 
# 4. The code is to be written in Python 3.x syntax. Latest versions of other packages maybe assumed.
# 
# 5. In CodeWrite Cells, the only outputs to be given are plots asked in the question. Nothing else to be output/printed.
# 
# 6. If TextWrite cells ask you to give accuracy/error/other numbers, you can print them on the code cells, but remove the print statements before submitting.
# 
# 7. Any runtime failures on the submitted notebook will get zero marks.
# 
# 8. All code must be written by you. Copying from other students/material on the web is strictly prohibited. Any violations will result in zero marks.
# 
# 10. All plots must be labelled properly, the labels/legends should be readable, all tables must have rows and columns named properly.
# 
# 11. Change the name of file with your roll no. For example cs15d203.ipynb (for notebook) and cs15d203.py (for plain python script)
# 
# 
# 
# 

# In[23]:


# Cell type : CodeRead
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures


# 
# **Cell type : TextRead**
# 
# 6b) Write a code to do polynomial regression with quadratic regularization that takes degree d and regularization parameter λ as input.

# In[29]:


# Cell type : CodeWrite
# write the function for Polynomial regression with quadratic regularization here.

def polyregression(Data, lambda_l, degree):
    # """ Build the regression model """

    # Arguments:
    # Data: Dataset
    # Lambda: regularization parameter
    # Degree: Degree of the polynomial

    # output: weights

    # return weights

    X = Data[:, 0]
    y = Data[:, 1]

    # Create polynomial features manually
    n_samples = len(X)
    X_poly = np.ones((n_samples, degree + 1))

    for d in range(1, degree + 1):
        X_poly[:, d] = X ** d

    # Ridge regression: w = (X^T X + lambda*I)^(-1) X^T y
    n_features = X_poly.shape[1]
    I = np.eye(n_features)
    I[0,0] = 0

    w = np.linalg.inv(X_poly.T @ X_poly + lambda_l * I) @ X_poly.T @ y

    return w


# 6c)Run the code for degree $d = 24$ and for each $\lambda$ in the set:
# 
# $$
# \{10^{-15},\ 10^{-9},\ 10^{-6},\ 10^{-3},\ 10^{-2},\ 10^{-1},\ 1,\ 10^{1},\ 10^{2},\ 10^{3},\ 10^{6},\ 10^{9},\ 10^{15}\}
# $$
# 
# 
#   i) Perform 5-fold cross-validation on the 100 data points (20 datapoints in each fold). For each fold, compute both training and validation errors using the mean squared error loss function. \\
#   ii) Calculate the average training and validation errors across the 5 folds.

# In[30]:


def KFold_Poly(Data):
    """ Split data for training and testing. Then train the model """
    """ Use the trained model to make predictions for test data """

    # Arguments: Dataset

    # output: Training_score, Validation_score

    # return Training_score, Validation_score

    degree = 24
    lambda_values = [1e-15, 1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e6, 1e9, 1e15]

    X = Data[:, 0]
    y = Data[:, 1]
    n_samples = len(X)
    n_folds = 5
    fold_size = n_samples // n_folds

    train_errors_all = []
    val_errors_all = []

    for lambda_l in lambda_values:
        train_errors_fold = []
        val_errors_fold = []

        for fold in range(n_folds):
            # Split data
            val_start = fold * fold_size
            val_end = (fold + 1) * fold_size

            X_val = X[val_start:val_end]
            y_val = y[val_start:val_end]

            X_train = np.concatenate([X[:val_start], X[val_end:]])
            y_train = np.concatenate([y[:val_start], y[val_end:]])

            # Train model
            w = polyregression(np.column_stack((X_train, y_train)), lambda_l, degree)

            # Create polynomial features for predictions
            X_train_poly = np.ones((len(X_train), degree + 1))
            X_val_poly = np.ones((len(X_val), degree + 1))

            for d in range(1, degree + 1):
                X_train_poly[:, d] = X_train ** d
                X_val_poly[:, d] = X_val ** d

            # Predictions and errors
            y_train_pred = X_train_poly @ w
            y_val_pred = X_val_poly @ w

            train_error = np.mean((y_train - y_train_pred) ** 2)
            val_error = np.mean((y_val - y_val_pred) ** 2)

            train_errors_fold.append(train_error)
            val_errors_fold.append(val_error)

        train_errors_all.append(np.mean(train_errors_fold))
        val_errors_all.append(np.mean(val_errors_fold))

    print("Cross-Validation Results (Degree=24):")
    print("λ Value\t\tTrain Error\tVal Error")
    print("-" * 40)
    for i, lambda_val in enumerate(lambda_values):
        print(f"{lambda_val:.0e}\t\t{train_errors_all[i]:.6f}\t{val_errors_all[i]:.6f}")

    return train_errors_all, val_errors_all


# 6d)  Construct a learning curve by plotting the average training and validation errors against the model complexity ($\log_{10} \lambda$). Based on this learning curve, identify the (i) model with the highest bias, (ii) model with the highest variance?, and (iii) the model that will work best on some unseen data.

# In[31]:


# Cell type : CodeWrite
# Write the code for plotting.

# Load data
data = np.loadtxt('bayes_variance_data.csv', delimiter=',',skiprows=1)

# Perform cross-validation
train_errors, val_errors = KFold_Poly(data)
lambda_values = [1e-15, 1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e6, 1e9, 1e15]
log_lambda = np.log10(lambda_values)

# Plot learning curve
plt.figure(figsize=(10, 6))
plt.plot(log_lambda, train_errors, 'b-o', label='Training Error')
plt.plot(log_lambda, val_errors, 'r-s', label='Validation Error')
plt.xlabel('log10($\\lambda$)')
plt.ylabel('Mean Squared Error')
plt.title('Learning Curve: Polynomial Regression (Degree=24)')
plt.legend()
plt.grid(True)
plt.show()


# 6e) Plot the fitted curve to the given data ($\hat{y}$ against $x$) for the three models reported in part (e).

# In[32]:


# Cell type : CodeWrite
# Write the code for plotting.

# Find key models
min_val_idx = np.argmin(val_errors)
high_bias_idx = len(lambda_values) - 1  # Highest lambda
high_variance_idx = 0  # Lowest lambda

key_indices = [high_variance_idx, min_val_idx, high_bias_idx]
titles = ['Highest Variance', 'Best Model', 'Highest Bias']

plt.figure(figsize=(15, 5))

for i, idx in enumerate(key_indices):
    plt.subplot(1, 3, i+1)

    # Train on full dataset
    w = polyregression(data, lambda_values[idx], 24)

    # Generate smooth curve
    x_plot = np.linspace(data[:, 0].min(), data[:, 0].max(), 300)
    x_plot_poly = np.ones((len(x_plot), 25))
    for d in range(1, 25):
        x_plot_poly[:, d] = x_plot ** d
    y_plot = x_plot_poly @ w

    # Plot
    plt.scatter(data[:, 0], data[:, 1], alpha=0.5, label='Data')
    plt.plot(x_plot, y_plot, 'r-', linewidth=2, label=f'λ={lambda_values[idx]:.0e}')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(titles[i])
    plt.legend()
    plt.grid(True)

plt.tight_layout()
plt.show()


# In[ ]:




