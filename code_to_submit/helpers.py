import numpy as np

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
    false_neg = (np.where(y==0, 1, 0)*np.where(preds==1, 1, 0)).sum()
    return [[true_pos, false_pos], [false_neg, true_neg]]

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
