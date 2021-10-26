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
    for iter in range(max_iters):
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
        if verbose and (iter % 100 == 0):
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))

    return losses, ws

def least_squares_GD(y, tx, initial_w, max_iters, gamma, verbose = False):
    losses, ws = gradient_descent_least_squares(y, tx, initial_w, max_iters, gamma, verbose = verbose)
    return ws[-1], losses[-1]


"""Least squares SGD"""

def stochastic_gradient_descent_least_squares(y, tx, initial_w, batch_size, max_iters, gamma, verbose = False):
    """Stochastic gradient descent algorithm."""
    ws, losses = [initial_w], []
    w = initial_w
    for iter in range(max_iters):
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
        if verbose and iter % 100 == 0:
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
    return losses, ws


def least_squares_SGD(y, tx, initial_w, max_iters, gamma, batch_size = 1, verbose = False):
    losses, ws = stochastic_gradient_descent_least_squares(y, tx, initial_w, batch_size, max_iters, gamma, verbose = verbose)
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
def sigmoid(t):
    """apply the sigmoid function on t."""
    return 1 / (1 + np.exp(-t))

def calculate_loss_nll(y, tx, w):
    """compute the loss: negative log likelihood."""
    p = tx @ w
    return -(y * np.log(sigmoid(p)) + (1 - y) * np.log(1 - sigmoid(p))).sum()

def calculate_gradient_nll(y, tx, w):
    """compute the gradient of loss."""
    return tx.T @ (sigmoid(tx @ w) - y)   

def learning_by_gradient_descent_nll(y, tx, w, gamma):
    """
    Do one step of gradient descent using logistic regression.
    Return the loss and the updated w.
    """
    # ***************************************************
    # compute the loss
    # ***************************************************
    loss = calculate_loss_nll(y, tx, w)
    # ***************************************************
    # compute the gradient
    # ***************************************************
    grad = calculate_gradient_nll(y, tx, w)
    # ***************************************************
    # update w
    # ***************************************************
    w = w - gamma * grad
    return loss, w

def logistic_regression(y, tx, initial_w, max_iters, gamma, verbose = False):
    ws = [initial_w]
    losses = []
    w = initial_w
    for iter in range(max_iters):
        # ***************************************************
        # compute gradient and loss
        # ***************************************************
        loss, grad = calculate_loss_nll(y, tx, w), calculate_gradient_nll(y, tx, w)
        # ***************************************************
        # update w by gradient
        # ***************************************************
        w = w - gamma * grad
        # store w and loss
        ws.append(w)
        losses.append(loss)
        if verbose and (iter % 100 == 0):
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
    return ws[-1], losses[-1]


"""Regularized logistic regression (GD or SGD)"""
def logistic_regression_l2pen_calculation(y, tx, w, lambda_):
    """return the loss, gradient"""
    # ***************************************************
    # INSERT YOUR CODE HERE
    # return loss, gradient, and Hessian: TODO
    # ***************************************************
    loss = calculate_loss_nll(y, tx, w) + (lambda_ * (np.linalg.norm(w)**2))
    grad = calculate_gradient_nll(y, tx, w) + (2 * lambda_ * w.T)
    return loss, grad

def logistic_regression_l1pen_calculation(y, tx, w, lambda_):
    """return the loss, gradient"""
    # ***************************************************
    # INSERT YOUR CODE HERE
    # return loss, gradient, and Hessian: TODO
    # ***************************************************
    loss = calculate_loss_nll(y, tx, w) + (lambda_ * (np.linalg.norm(w, ord=1)))
    g = 0 * w
    g[w > 0] = 1
    g[w < 0] = -1
    grad = calculate_gradient_nll(y, tx, w) + (lambda_ * g.T)
    return loss, grad


#def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma, verbose = False, reg='l2'):
#    ws = [initial_w]
#    losses = []
#    w = initial_w
#    for iter in range(max_iters):
#        # ***************************************************
#        # compute gradient and loss
#        # ***************************************************
#        if reg == 'l1':
#            loss, grad = logistic_regression_l1pen_calculation(y, tx, w, lambda_)
#        else:
#            loss, grad = logistic_regression_l2pen_calculation(y, tx, w, lambda_)
#        # ***************************************************
#        # update w by gradient
#        # ***************************************************
#        w = w - gamma * grad
#        # store w and loss
#        ws.append(w)
#        losses.append(loss)
#        if verbose and (iter % 100 == 0):
#            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
#    return ws[-1], losses[-1]

def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma, verbose = False, reg='l2', freq = 500):
    #ws = [initial_w]
    #losses = []
    w = initial_w
    for iter in range(max_iters):
        # ***************************************************
        # compute gradient and loss
        # ***************************************************
        if reg == 'l1':
            loss, grad = logistic_regression_l1pen_calculation(y, tx, w, lambda_)
        else:
            loss, grad = logistic_regression_l2pen_calculation(y, tx, w, lambda_)
        # ***************************************************
        # update w by gradient
        # ***************************************************
        w = w - gamma * grad
        # store w and loss
        #ws.append(w)
        #losses.append(loss)
        if verbose and (iter % freq == 0):
           print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
    #return ws[-1], losses[-1]
    return w, loss
