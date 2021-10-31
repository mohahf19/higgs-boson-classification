import csv
import numpy as np
from numpy.lib import ufunclike
from implementations import sigmoid, logistic_regression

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
    # if there are inf/nan values from augmentation, replace them by 0
    x[np.isnan(x) | np.isinf(x)] = 0
    mean_x = np.mean(x, axis=0)
    x = x - mean_x
    std_x = np.std(x, axis = 0)
    """
        If the standard deviation is 0, then we have a constant column
        The constant column will be zeroed out by the mean, so we just set
            its standard deviation to 1 ()
        Note: sklearn does the same in  _handle_zeros_in_scale
    """
    std_x[std_x == 0] = 1
    x = x / std_x
    # if there are inf/nan values after dividng by std, replace them by 0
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

def accuracy_metric(y, ypred):
    return (y == ypred).sum() / len(y)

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


def augment(function, tX, tx, order = 0, sel_features = []):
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
    elif function == 'interaction':
        pairs = gen_pairs(sel_features)
        app = np.zeros((tx.shape[0], len(pairs)))
        if sel_features:
            t = tx.copy()
            for p_ind, pair in enumerate(pairs):
                i,j = pair
                app[:, p_ind] = tX[:, i]*tX[:, j]
        else:
            print('You chose interactions in augmentation. Please pass the selected features as a list too!')
    app, mean, std = standardize(app)
    return np.hstack((tx, app)), mean, std

def augment_dataset(x, trig_degree, poly_degree, log, inv = False,
                    verbose=False, sel_features = []):
    """Augment with: sin/cos with periods up to trig_degree
                     polynomial expansion up to poly_degree
                     log if log is true
                     1/x if inv is true
                     feature interactions of sel_features if passed
    """
    # Define logging function
    def logger(x): return verbose and print(x.shape)
    tx = x.copy()
    tX = tx.copy()

    # Define means and stds lists
    means, stds = [], []

    # Trig. functions
    for j in range(1, trig_degree + 1):
        logger(tx)
        tx, mean, std = augment('sin', tX, tx, j)
        means.append(mean)
        stds.append(std)
        tx, mean, std = augment('cos', tX, tx, j)
        means.append(mean)
        stds.append(std)

    # Polynomial expansion
    for j in range(2, poly_degree + 1):
        logger(tx)
        tx, mean, std = augment('x', tX, tx, j)
        means.append(mean)
        stds.append(std)

    if log:
        logger(tx)
        tx, mean, std = augment('log', tX, tx, 1)
        means.append(mean)
        stds.append(std)

    if inv:
        logger(tx)
        tx, mean, std = augment('x', tX, tx, -1)
        means.append(mean)
        stds.append(std)

    if sel_features:
        logger(tx)
        tx, mean, std = augment('interaction', tX, tx, sel_features=sel_features)
        means.append(mean)
        stds.append(std)
    
    logger(tx)

    return tx, means, stds

""" Predicts the classes given the matrix tx and weights w
    Returns an array of predictions based on the optional parameter submission
    If submission is true, it encodes with {-1,1}. Otherwise, it uses {0,1}
"""
def get_predictions(tx, w, submission = False):
    preds = sigmoid(tx @ w)
    preds[preds > 0.5] = 1
    if submission:
        preds[preds <= 0.5] = -1
    else:
        preds[preds <= 0.5] = 0
    return preds

""" Trains a logistic regression model on each of the four categories
    The categories are given by PRI_jet_num
    Returns a 4-tuple of (weights, losses, means, stds, predictions)
"""


def train_on_categs(y, x, jet_id, sel_features=[], feature_augmentation=True):
        # separate the datasets by categories
        categs = x[:, jet_id]
        n_categs = len(np.unique(categs))
        datasets = []
        for i in range(n_categs):
            datasets.append(np.delete(x[categs == i, ], jet_id, 1))

        # train a model on each dataset
        ws, losses = [], []
        means, stds = [], []
        preds = 0 * y
        for i in range(n_categs):
            categ_means = []
            categ_stds = []
            # get the dataset and standardize
            # print('Working on category', i)
            xtr = datasets[i]
            n, p = xtr.shape
            
            xs, first_mean, first_std = standardize(xtr)
            categ_means.append(first_mean)
            categ_stds.append(first_std)

            # Augment the dataset
            if feature_augmentation:
                trig_degree, poly_degree, log, inv = 3, 3, True, False

                xs, x_mean, x_std = augment_dataset(xs,trig_degree, poly_degree,
                                                log, inv, verbose = False, 
                                                sel_features = sel_features)

                categ_means.append(x_mean)
                categ_stds.append(x_std)
            else:
                print('No augmentation! size is', xs.shape)

            # Append a ones column
            tx = np.c_[np.ones(n), xs]

            means.append(categ_means)
            stds.append(categ_stds)

            # get the labels for this dataset only
            yx = y[categs == i]

            # train logsitic regression
            max_iters = 10000
            gamma = 1e-7
            wz = np.zeros(tx.shape[1])
            verbose = True
            w, loss = logistic_regression(
                yx, tx, wz, max_iters, gamma, verbose=verbose)

            verbose and print()

            # predict and save the predictions

            preds[categs == i] = get_predictions(tx, w)
            ws.append(w)
            losses.append(loss)

        return ws, losses, means, stds, preds


""" Trains the final model on the training dataset
    The final model splits on DER_mass_transverse_met_lep's median value
        and then splits again on each category of PRI_jet_num
    Returns a 4-tuple of weights, losses, means, stds
"""
def train_model(y, xtr, feature_augmentation = True):
    jet_id = 22
    mass_id = 1

    # Split the data based on the median of DER_mass_transverse_met_lep
    #split_limit = np.median(xtr[:, mass_id])
    split_limit = 28
    first_split = xtr[:, mass_id] > split_limit
    second_split = xtr[:, mass_id] <= split_limit

    first_data, second_data = xtr[first_split,:], xtr[second_split,:]

    datasets = [first_data, second_data]
    splits = [first_split, second_split]

    preds = 0 * y
    ws, losses, means, stds = ([] for _ in range(4))
    # select 10 random features
    p = xtr.shape[1]-1
    feature_inds = np.arange(p)
    # np.random.shuffle(feature_inds)
    sel_features = list(feature_inds[:p])

    for split_indices, split_data in zip(splits, datasets):
        #print('Working on split with number of elements:', sum(split_indices))
        data_ws, data_losses, data_means, data_stds, data_preds = train_on_categs(
            y[split_indices], split_data, jet_id, sel_features= sel_features,
            feature_augmentation=feature_augmentation)
        ws.append(data_ws)
        losses.append(data_losses)
        means.append(data_means)
        stds.append(data_stds)
        preds[split_indices] = data_preds
    
    return ws, losses, means, stds, preds


""" Predicts the final model on the test set
    The final model splits on DER_mass_transverse_met_lep'
        and then splits again on each category of PRI_jet_num
    Returns a the predictions
"""


def predict_model(xte, ws, means, stds, feature_augmentation = True):
    jet_id = 22
    mass_id = 1

    split_limit = 28
    indices = [xte[:, mass_id] > split_limit,
               xte[:, mass_id] <= split_limit]

    predictions = 0 * xte[:,0]
    p = xte.shape[1]-1
    feature_inds = np.arange(p)
    # np.random.shuffle(feature_inds)
    sel_features = list(feature_inds[:p])


    for i, inds in  enumerate(indices):
        sws = ws[i]
        smeans = means[i]
        sstds = stds[i]
        p = predict_on_categs(xte[inds,:], sws, smeans,
                              sstds, jet_id, sel_features = sel_features,
                              feature_augmentation=feature_augmentation)
        predictions[inds] = p
    return predictions


def augment_on_test(function, tX, tx, mean, std, order=0, sel_features=[]):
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
    elif function == 'interaction':
        pairs = gen_pairs(sel_features)
        app = np.zeros((tx.shape[0], len(pairs)))
        if sel_features:
            t = tx.copy()
            for p_ind, pair in enumerate(pairs):
                i, j = pair
                app[:, p_ind] = tX[:, i]*tX[:, j]
        else:
            print(
                'You chose interactions in augmentation. Please pass the selected features as a list too!')
    app = shift_and_scale(app, mean, std)
    return np.hstack((tx, app))


def augment_dataset_test(x, means, stds, trig_degree, poly_degree, log, inv=False,
                         verbose=False, sel_features = []):
    def logger(x): return verbose and print(x.shape)
    tx = x.copy()
    tX = tx.copy()
    ctr = 0

    for j in range(1, trig_degree + 1):
        logger(tx)
        tx = augment_on_test('sin', tX, tx, means[ctr], stds[ctr], order = j)
        ctr += 1
        tx = augment_on_test('cos', tX, tx, means[ctr], stds[ctr], order=j)
        ctr +=1 
    
    for j in range(2, poly_degree + 1):
        logger(tx)
        tx = augment_on_test('x', tX, tx, means[ctr], stds[ctr], order=j)
        ctr += 1

    if log:
        logger(tx)
        tx = augment_on_test('log', tX, tx, means[ctr], stds[ctr], order=1)
        ctr += 1

    if inv:
        logger(tx)
        tx = augment_on_test('x', tX, tx, means[ctr], stds[ctr], order=-1)
        ctr += 1

    if sel_features:
        logger(tx)
        tx = augment_on_test('interaction', tX, tx, means[ctr], stds[ctr], sel_features=sel_features)
        ctr += 1    
    logger(tx)
    return tx


def predict_on_categs(x, ws, means, stds, jet_id, sel_features= [], feature_augmentation = True):
    categs = x[:, jet_id]
    n_categs = len(np.unique(categs))
    n,p = x.shape
    preds = - np.ones(n)
    for i in range(n_categs):
        #print('Working on category', i)
        xte = np.delete(x[categs == i, ], jet_id, 1)
        dmean, dstd = means[i][0], stds[i][0]
        

        # scale and shift the original dataset
        xs = shift_and_scale(xte, dmean, dstd)

        # feature augment
        if feature_augmentation:
            aug_means, aug_stds = means[i][1], stds[i][1]
            trig_degree, poly_degree, log= 3, 3, True
            xs = augment_dataset_test(xs, aug_means, aug_stds, trig_degree, poly_degree,
                                    log, verbose=False,
                                    sel_features=sel_features)
            print('Augmented! xs size is', xs.shape)
        else:
            print('Not augmenting! xs size', xs.shape)

        tx = np.c_[np.ones(xs.shape[0]), xs]

        w = ws[i]
        preds_categs = get_predictions(tx, w, submission = True)
        preds[categs==i] = preds_categs
    return preds

def gen_pairs(l):
    n = len(l)
    pairs = []
    for i in range(n):
        for j in range(i+1, n):
            pairs.append((l[i], l[j]))
    return pairs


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

def add_losses(losses):
    sumt = 0
    for l in losses:
        sumt += sum(l)
    return sumt
