import numpy as np
from helpers import *
from implementations import *

def build_k_indices(y, k_fold, seed=1):
    """build k sets of indices for k-fold."""
    num_row = y.shape[0]
    interval = int(num_row / k_fold)
    np.random.seed(seed)
    indices = np.random.permutation(num_row)
    k_indices = [indices[k * interval: (k + 1) * interval]
                 for k in range(k_fold)]
    return np.array(k_indices)

def cross_validation(y, x, k_indices, k, lambda_, w, max_iters, gamma):
    """return the loss of ridge regression."""
    # ***************************************************
    # get k'th subgroup in test, others in train
    # ***************************************************
    #testing
    y_te = y[k_indices[k]]
    x_te = x[k_indices[k]]
    #training
    ind = k_indices[~(np.arange(k_indices.shape[0]) == k)] #indices
    ind = ind.reshape(-1)
    y_tr = y[ind]
    x_tr = x[ind]
    # ***************************************************
    # Logistic regression
    # ***************************************************
    ws, mse = reg_logistic_regression(y_tr, x_tr, lambda_, w, max_iters, gamma, verbose = False, reg='l2')
    # ***************************************************
    # calculate the loss for train and test data
    # ***************************************************
    #loss_tr = compute_loss(y_tr, x_tr, w)
    #loss_te = compute_loss(y_te, x_te, w)
    loss_tr = calculate_loss_nll(y_tr, x_tr, w)
    loss_te = calculate_loss_nll(y_te, x_te, w)
    #print accuracy
    print("Accuracy training", get_accuracy(y_tr,x_tr,w))
    print("Accuracy testing", get_accuracy(y_te,x_te,w))
    return loss_tr, loss_te, ws
