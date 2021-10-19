# -*- coding: utf-8 -*-
"""Exercise 3.

Least Square
"""

import numpy as np
from costs import *

def least_squares(y, tx):
    # we will use np.linalg.solve to find a good, numerically stable solution
    A = tx.T @ tx
    b = tx.T @ y
    # now we want to find w that solves Aw = b
    w = np.linalg.solve(A, b)
    mse = compute_loss(y, tx, w)
    return mse, w
