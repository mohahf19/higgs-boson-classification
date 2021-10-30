import numpy as np
from helpers import *
from implementations import *
import os

"""We are dealing with divide by zeros in our code
   Hence we are disabling the warning error
"""
np.seterr(divide='ignore')

def main():
    """Dataset paths"""
    # Training path
    tr_path = 'data/train.csv'

    # Test path
    te_path = 'data/test.csv'

    """Start by loading the datasets"""
    ytr, xtr, _ = load_csv_data(tr_path, zero_one = True)

    """Median imputation"""
    xtr[xtr == -999] = np.nan
    xtr_median = np.nanmedian(xtr, axis=0)
    xtr = np.where(np.isnan(xtr), xtr_median * np.ones(xtr.shape), xtr)

    """Training the model"""
    ws, losses, means, stds, preds = train_model(ytr, xtr)
    print('accuracy:', accuracy_metric(ytr, preds))
    sumt = 0
    for l in losses:
        sumt += sum(l)
    print('Loss is:', sumt)

    """Load the test set"""
    _, xte, test_ids = load_csv_data(te_path)

    """Impute test set"""
    xte[xte == -999] = np.nan
    xte = np.where(np.isnan(xte), xtr_median * np.ones(xte.shape), xte)

    predictions = predict_model(xte, ws, means, stds)

    create_csv_submission(test_ids, predictions, 'code_to_submit/submissions/test.csv')

if __name__ == '__main__':
    main()

