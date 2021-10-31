import numpy as np
import csv

"""Compute the MSE loss"""
def compute_mse(y, tx, w):
    """compute the loss by mse."""
    e = y - tx.dot(w)
    mse = e.dot(e) / (2 * len(e))
    return mse

def compute_loss(y, tx, w):
    return compute_mse(y, tx, w)

"""Required function implementations"""

"""Gradient for least squares"""
def compute_gradient_least_squares(y, tx, w):
    """Compute the gradient."""
    N = tx.shape[0]
    e = y - np.dot(tx, w)
    return - np.dot(tx.T, e) / N 

"""Least squares GD"""
def least_squares_GD(y, tx, initial_w, max_iters, gamma, verbose = False):
    """Gradient descent algorithm."""
    loss = np.inf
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
        if verbose and (iter % 100 == 0):
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
    return w, loss

"""Least squares SGD"""
def least_squares_SGD(y, tx, initial_w, max_iters, gamma, batch_size = 1, verbose = False):
    """Stochastic gradient descent algorithm."""
    loss = np.inf
    w = initial_w
    for iter in range(max_iters):
        # get the batch
        indices = np.random.choice(tx.shape[0], batch_size)
        ybatch, xbatch = y[indices], tx[indices,:]
        # get the gradient
        loss, grad = compute_loss(y, tx, w), compute_gradient_least_squares(ybatch, xbatch, w)
        # update the weight
        w = w - gamma * grad
        if verbose and iter % 100 == 0:
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
    return w, loss

"""Least squares (normal eq.)"""
def least_squares(y, tx, lstsq = False):
    """Returns the solution w* = argmin_w ||y-Xw||^2 with the loss"""
    # rewrite the problem as solving Aw=b for w
    A = tx.T @ tx
    b = tx.T @ y
    # we provide both implementations, using .solve and .lstsq
    # .lstsq finds the least squares solution
    if lstsq:
        w, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    else:
        w = np.linalg.solve(A, b)

    mse = compute_loss(y, tx, w)
    return w, mse


"""Ridge regression (normal eq.)"""
def ridge_regression(y, tx, lambda_, lstsq = False):
    """Returns the solution w* = argmin_w ||y-Xw||^2 + lambda ||w||^2 with the loss
       Initialize the parameters and set up the problem as finding
       w that best solves Ax=b
    """
    N, p = tx.shape
    A = (tx.T @ tx) + (2*N*lambda_ * np.eye(p))
    b = tx.T @ y
    
    if lstsq:
        w, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    else:
        w = np.linalg.solve(A, b)  
    mse = compute_loss(y, tx, w)
    return w, mse

"""Logistic regression Helpers"""
def sigmoid(t):
    """Apply the sigmoid function on t."""
    return 1 / (1 + np.exp(-t))

def calculate_loss_nll(y, tx, w):
    """compute the loss: negative log likelihood."""
    p = tx @ w
    return np.nansum(-(y * np.log(sigmoid(p)) + (1 - y) * np.log(1 - sigmoid(p))))

def calculate_gradient_nll(y, tx, w):
    """compute the gradient of loss."""
    return tx.T @ (sigmoid(tx @ w) - y)   

def learning_by_gradient_descent_nll(y, tx, w, gamma):
    """
    Do one step of gradient descent using logistic regression.
    Return the loss and the updated w.
    """
    # compute the loss
    loss = calculate_loss_nll(y, tx, w)
    # compute the gradient
    grad = calculate_gradient_nll(y, tx, w)
    # update w
    w = w - gamma * grad
    return loss, w

"""Logistic Regression (using GD)"""
def logistic_regression(y, tx, initial_w, max_iters, gamma, verbose = False):
    w = initial_w
    loss = np.inf
    for iter in range(max_iters):
        # compute gradient and loss
        loss, grad = calculate_loss_nll(y, tx, w), calculate_gradient_nll(y, tx, w)
        # update w by gradient
        w = w - gamma * grad
        if verbose and (iter % 1000 == 0):
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
    return w, loss

"""
    Calculate the loss and the gradient for l1 and l2 regulated 
    logistic regression problems
"""
def logistic_regression_l2pen_calculation(y, tx, w, lambda_):
    """return the loss, gradient with l2 penalty"""
    loss = calculate_loss_nll(y, tx, w) + (lambda_ * (np.linalg.norm(w)**2))
    grad = calculate_gradient_nll(y, tx, w) + (2 * lambda_ * w.T)
    return loss, grad

def logistic_regression_l1pen_calculation(y, tx, w, lambda_):
    """return the loss, gradient with l1 penalty"""
    loss = calculate_loss_nll(y, tx, w) + (lambda_ * (np.linalg.norm(w, ord=1)))
    # g_i = sgn(w_i)
    g = 0 * w
    g[w > 0] = 1
    g[w < 0] = -1
    grad = calculate_gradient_nll(y, tx, w) + (lambda_ * g.T)
    return loss, grad

"""Regularized (l1/l2) Logistic Regression"""
def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma, verbose = False, reg='l2'):
    w = initial_w
    loss = np.inf
    for iter in range(max_iters):
        # compute gradient and loss based on the regularization method
        if reg == 'l1':
            loss, grad = logistic_regression_l1pen_calculation(y, tx, w, lambda_)
        else:
            loss, grad = logistic_regression_l2pen_calculation(y, tx, w, lambda_)
        # update w by gradient
        w = w - gamma * grad
        if verbose and (iter % 100 == 0):
           print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
    return w, loss