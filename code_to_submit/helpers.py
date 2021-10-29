import numpy as np
from implementations import sigmoid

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

def shift_and_scale(x, mean, std):
    """Used to standardise a test dataset."""
    x = x - mean
    x = x / std
    x[np.isnan(x) | np.isinf(x)] = 0
    return x

def standardize(x):
    """Standardize the original data set."""
    mean_x = np.mean(x, axis=0)
    x = x - mean_x
    std_x = np.std(x, axis = 0)
    x = x / std_x
    x[np.isnan(x) | np.isinf(x)]= 0
    return x, mean_x, std_x

def build_k_indices(y, k_fold, seed=1):
    """build k sets of indices for k-fold."""
    num_row = y.shape[0]
    interval = int(num_row / k_fold)
    np.random.seed(seed)
    indices = np.random.permutation(num_row)
    k_indices = [indices[k * interval: (k + 1) * interval]
                 for k in range(k_fold)]
    return np.array(k_indices)

def sigmoid(t):
    "calculate sigmoid"
    return 1/(1+np.exp(-t))

def get_preds(x,w):
    return (sigmoid(x@w)>0.5).astype('int')

def get_accuracy(y,x,w):
    preds=get_preds(x,w)
    return 1-((y-preds)**2).sum()/len(y)

def get_confusion_matrix(y, x, w):
    preds=sigmoid(x@w)>0.5
    true_pos = (np.where(y==1, 1, 0)*np.where(preds==1, 1, 0)).sum()
    true_neg = (np.where(y==0, 1, 0)*np.where(preds==0, 1, 0)).sum()
    false_pos = (np.where(y==0, 1, 0)*np.where(preds==1, 1, 0)).sum()
    false_neg = (np.where(y==1, 1, 0)*np.where(preds==0, 1, 0)).sum()
    return [[true_pos, false_pos], [false_neg, true_neg]]


def augment(function, tX, tx, order):
    """
    function is one of [1, x, log, sin, cos, tan, sinh, cosh, tanh, exp]
    tX is matrix to apply function to
    tx is matrix to append result to
    order is the power to put the function to
    note: if trigonometric then order changes the period
    """
    if function == '1':
        return np.hstack((np.ones((tx.shape[0], 1)), tx))
    elif function == 'x':
        app = tX**(order)
    elif function == 'log':
        app = (np.log(np.abs(tX)))**(order)
    elif function == 'exp':
        app = (np.exp(tX))**(order)
    elif function == 'sinh':
        app = (np.sinh(tX))**(order)
    elif function == 'cosh':
        app = (np.cosh(tX))**(order)
    elif function == 'tanh':
        app = (np.tanh(tX))**(order)
    elif function == 'sin':
        app = (np.sin((order)*tX))
    elif function == 'cos':
        app = (np.cos((order)*tX))
    elif function == 'tan':
        app = (np.tan((order)*tX))
    return np.hstack((tx, app))

def augment_dataset(x, trig_degree, poly_degree, log, inv, verbose = False):
    """Augment with: sin/cos with periods up to trig_degree
                     polynomial expansion up to poly_degree
                     log if log is true
                     1/x if inv is true
    """
    # Define logging function
    logger = lambda x: verbose and print(x.shape)
    tx = x.copy()
    tX = tx.copy()

    # Trig. functions
    for j in range(1, trig_degree + 1):
        logger(tx)
        tx = augment('sin', tX, tx, j)
        tx = augment('cos', tX, tx, j)

    # Polynomial expansion
    for j in range(2, poly_degree + 1):
        logger(tx)
        tx = augment('x', tX, tx, j)

    if log:
        logger(tx)
        tx = augment('log', tX, tx, 1)
    if inv:
        logger(tx)
        tx = augment('x', tX, tx, -1)
    logger(tx)

    return tx

def create_csv_submission(ids, y_pred, name):
    """
    Creates an output file in .csv format for submission to Kaggle or AIcrowd
    Arguments: ids (event ids associated with each prediction)
               y_pred (predicted class labels)
               name (string name of .csv output file to be created)
    """
    with open(name, 'w', newline='') as csvfile:
        fieldnames = ['Id', 'Prediction']
        writer = csv.DictWriter(csvfile, delimiter=",", fieldnames=fieldnames)
        writer.writeheader()
        for r1, r2 in zip(ids, y_pred):
            writer.writerow({'Id':int(r1),'Prediction':int(r2)})
