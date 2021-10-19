# -*- coding: utf-8 -*-
"""Exercise 3.

Split the dataset based on the given ratio.
"""


import numpy as np


def split_data(x, y, ratio, seed=1):
    """split the dataset based on the split ratio."""
    # set seed
    np.random.seed(seed)
    # ***************************************************
    # split the data based on the given ratio
    # ***************************************************
    N = x.shape[0]
    ntr = int(N * ratio)
    nte = N - ntr
    ind = np.arange(N)
    # shuffle the indices
    np.random.shuffle(ind)
    # split the indices
    tr_ind, te_ind = ind[0:ntr], ind[ntr:N]
    # split the datasets
    xtr, xte = x[tr_ind], x[te_ind]
    ytr, yte = y[tr_ind], y[te_ind]
    return xtr, xte, ytr, yte
