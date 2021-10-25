# -*- coding: utf-8 -*-
"""some helper functions."""

import numpy as np
import csv
from implementations import sigmoid


def standardize(x):
    """Standardize the original data set."""
    mean_x = np.mean(x, axis=0)
    x = x - mean_x
    std_x = np.std(x, axis = 0)
    x = x / std_x
    x[np.isnan(x) | np.isinf(x)]= 0
    return x, mean_x, std_x


def build_model_data(y, x):
    """Form (y,tX) to get regression data in matrix form."""
    num_samples = len(y)
    tx = np.c_[np.ones(num_samples), x]
    return y, tx

def load_csv_data(data_path, sub_sample=False, zero_one = False):
    """Loads data and returns y (class labels), tX (features) and ids (event ids)"""
    y = np.genfromtxt(data_path, delimiter=",", skip_header=1, dtype=str, usecols=1)
    x = np.genfromtxt(data_path, delimiter=",", skip_header=1)
    ids = x[:, 0].astype(np.int)
    input_data = x[:, 2:]

    # convert class labels from strings to binary (-1,1)
    yb = np.ones(len(y))
    if zero_one:
        yb[np.where(y=='b')] = 0
    else:
        yb[np.where(y=='b')] = -1

    
    # sub-sample
    if sub_sample:
        yb = yb[::50]
        input_data = input_data[::50]
        ids = ids[::50]



    return yb, input_data, ids


def predict_labels(weights, data):
    """Generates class predictions given weights, and a test data matrix"""
    y_pred = np.dot(data, weights)
    y_pred[np.where(y_pred <= 0)] = -1
    y_pred[np.where(y_pred > 0)] = 1
    
    return y_pred


def create_csv_submission(ids, y_pred, name):
    """
    Creates an output file in .csv format for submission to Kaggle or AIcrowd
    Arguments: ids (event ids associated with each prediction)
               y_pred (predicted class labels)
               name (string name of .csv output file to be created)
    """
    with open(name, 'w') as csvfile:
        fieldnames = ['Id', 'Prediction']
        writer = csv.DictWriter(csvfile, delimiter=",", fieldnames=fieldnames)
        writer.writeheader()
        for r1, r2 in zip(ids, y_pred):
            writer.writerow({'Id':int(r1),'Prediction':int(r2)})

def get_predictions(tx, w):
    preds = sigmoid(tx @ w)
    preds[preds > 0.5] = 1
    preds[preds <= 0.5] = 0 
    return preds

def get_predictions_for_submission(tx, w, predict = get_predictions):
    preds = predict(tx, w)
    preds[preds == 0] = -1
    return preds



def augment(function, tX, tx, order):
    """
    function is one of [1, x, log, sin, cos, tan, sinh, cosh, tanh, exp]
    tX is matrix to apply function to
    tx is matrix to append result to
    order is the power to put the function to (note: if trigonometric then changes the period)
    """
    standardise = lambda x: standardize(x)[0]
    if function=='1':
        return np.hstack((np.ones((tx.shape[0],1)),tx))
    elif function=='x':
        app=tX**(order)
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='log':
        app = (np.log(np.abs(tX)))**(order)
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='exp':
        app=(np.exp(tX))**(order)
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='sinh':
        app=(np.sinh(tX))**(order)
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='cosh':
        app=(np.cosh(tX))**(order)
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='tanh':
        app=(np.tanh(tX))**(order)
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='sin':
        app=(np.sin((order)*tX))
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='cos':
        app=(np.cos((order)*tX))
        app=standardise(app)
        return np.hstack((tx,app))
    elif function=='tan':
        app=(np.tan((order)*tX))
        app=standardise(app)
        return np.hstack((tx,app))


def prep_augmentation_mohamad(x, degree = 8):
    tx = x.copy()
    tX = tx.copy()
    

    for j in range(1,4):
        print(tx.shape)
        tx=augment('sin', tX, tx, j)
        tx=augment('cos', tX, tx, j)
        
    for j in range(2, degree + 1):
        print(tx.shape)
        tx = augment('x', tX, tx, j)

    tx = augment('log', tX, tx, 1)
    print(tx.shape)
    tx = augment('x', tX, tx, -1)
    print(tx.shape)

    tx = np.c_[np.ones(x.shape[0]), tx]
    print(tx.shape)

    return tx

def shift_and_scale(x, mean, std):
    x = x - mean
    x = x / std
    x[np.isnan(x) | np.isinf(x)] = 0 
    return x
    
def get_predictions_on_categs(x, ws, means, stds, jet_id, pred_function = get_predictions, degree = 8):
    categs = x[:, jet_id]
    n_categs = len(np.unique(categs))
    print('There are {} categories'.format(n_categs))
    n, p = x.shape
    print('Shape of input:', n, p)
    preds = - np.ones(n)
    ctr = 0
    for i in range(n_categs):
        print('Working on category', i, 'which has', sum(categs==i))
        xte = np.delete(x[categs == i, ], jet_id, 1)
        print('Input shape:', xte.shape)
        xs = shift_and_scale(xte, means[i], stds[i])
        
        tx = prep_augmentation_mohamad(xs, degree = degree)

        w = ws[i]
        print(tx.shape, w.shape)
        preds_categ = pred_function(tx, w)
        preds[categs == i] = preds_categ
        ctr += len(preds_categ)
    print('Done: ', ctr, preds.shape)
    return preds

def train_on_categs(y, x, jet_id):
    # separate the datasets by categories
    categs = x[:, jet_id]
    n_categs = len(np.unique(categs))
    datasets = []
    for i in range(n_categs):
        datasets.append(np.delete(x[categs == i, ], jet_id, 1))
    
    # train a model on each dataset
    ws, losses = [], []
    means, stds = [], []
    preds = 0* y
    for i in range(n_categs):
        # get the dataset and standardize
        print('Working on category', i)
        xtr = datasets[i]
        n,p = xtr.shape
        xs, x_mean, x_std = standardize(xtr)
        means.append(x_mean)
        stds.append(x_std)

        # augment the dataset using feature expansion
        tx = prep_augmentation_mohamad(xs, degree = 3)

        # get the labels for this dataset only
        yx = y[categs == i]


        # train logsitic regression

        max_iters = 2000
        gamma = 1e-7
        lambda_ = 0
        wz = np.zeros(tx.shape[1])

        from implementations import reg_logistic_regression

        w, loss = reg_logistic_regression(yx, tx, lambda_, wz, max_iters, gamma,verbose = True, reg = 'l1')

        # predict and save the predictions

        preds[categs == i] = get_predictions(tx, w)
        ws.append(w)
        losses.append(loss)
    
    return ws, losses, means, stds, preds

        