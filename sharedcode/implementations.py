# -*- coding: utf-8 -*-
"""Implementations File"""
import numpy as np
from costs import *

"""Gradient for least squares"""

def compute_gradient_least_squares(y, tx, w):
    """Compute the gradient."""
    # compute gradient and loss
    N = tx.shape[0]
    e = y - np.dot(tx, w)
    return - np.dot(tx.T, e) / N 


"""Least squares GD"""

def gradient_descent_least_squares(y, tx, initial_w, max_iters, gamma, verbose = False):
    """Gradient descent algorithm."""
    # Define parameters to store w and loss
    ws = [initial_w]
    losses = []
    w = initial_w
    for n_iter in range(max_iters):
        # ***************************************************
        # compute gradient and loss
        # ***************************************************
        loss, grad = compute_loss(y, tx, w), compute_gradient_least_squares(y, tx, w)
        # ***************************************************
        # update w by gradient
        # ***************************************************
        w = w - gamma * grad
        # store w and loss
        ws.append(w)
        losses.append(loss)
        if verbose:
            print("Gradient Descent({bi}/{ti}): loss={l}, w0={w0}, w1={w1}".format(
                bi=n_iter, ti=max_iters - 1, l=loss, w0=w[0], w1=w[1]))

    return losses, ws

def least_squares_GD(y, tx, initial_w, max_iters, gamma):
    losses, ws = gradient_descent_least_squares(y, tx, initial_w, max_iters, gamma)
    return ws[-1], losses[-1]


"""Least squares SGD"""

def stochastic_gradient_descent_least_squares(y, tx, initial_w, batch_size, max_iters, gamma, verbose = False):
    """Stochastic gradient descent algorithm."""
    ws, losses = [initial_w], []
    w = initial_w
    for n_iter in range(max_iters):
        # get the batch
        indices = np.random.choice(tx.shape[0], batch_size)
        ybatch, xbatch = y[indices], tx[indices,:]
        # get the gradient
        loss, grad = compute_loss(y, tx, w), compute_gradient_least_squares(ybatch, xbatch, w)
        # update the weight
        w = w - gamma * grad
        # store w and loss
        losses.append(loss)
        ws.append(w)
        if verbose:
            print("Gradient Descent({bi}/{ti}): loss={l}, w0={w0}, w1={w1}".format(
                  bi=n_iter, ti=max_iters - 1, l=loss, w0=w[0], w1=w[1]))
    return losses, ws


def least_squares_SGD(y, tx, initial_w, max_iters, gamma):
    batch_size = 1
    losses, ws = stochastic_gradient_descent_least_squares(y, tx, initial_w, batch_size, max_iters, gamma)
    return ws[-1], losses[-1]

"""Least squares (normal eq.)"""

def least_squares(y, tx, lstsq = False):
    """Returns the solution w* = argmin_w ||y-Xw||^2 with the loss"""
    # we will use np.linalg.solve to find a good, numerically stable solution
    A = tx.T @ tx
    b = tx.T @ y
    # now we want to find w that solves Aw = b
    if lstsq:
        w, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    else:
        w = np.linalg.solve(A, b)

    mse = compute_loss(y, tx, w)
    return w, mse


"""Ridge regression (normal eq.)"""
def ridge_regression(y, tx, lambda_, lstsq = False):
    """Returns the solution w* = argmin_w ||y-Xw||^2 + lambda ||w||^2 with the loss"""

    # ***************************************************
    # ridge regression
    # ***************************************************
    N, p = tx.shape
    A = (tx.T @ tx) + (2*N*lambda_ * np.eye(p))
    b = tx.T @ y
    
    if lstsq:
        w, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    else:
        w = np.linalg.solve(A, b)  
    mse = compute_loss(y, tx, w)
    return w, mse

"""Logistic regression (GD or SGD)"""

"""Regularized logistic regression (GD or SGD)"""