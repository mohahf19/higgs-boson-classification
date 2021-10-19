# -*- coding: utf-8 -*-
"""Exercise 3.

Ridge Regression
"""

import numpy as np
from costs import *


def ridge_regression(y, tx, lambda_):
    """implement ridge regression."""
    # ***************************************************
    # INSERT YOUR CODE HERE
    # ridge regression: TODO
    # ***************************************************
    N, p = tx.shape
    A = (tx.T @ tx) + (2*N*lambda_ * np.eye(p))
    b = tx.T @ y
    w = np.linalg.solve(A, b)
    mse = compute_loss(y, tx, w)
    return mse, w
