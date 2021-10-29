import numpy as np

from implementations import *
from helpers import *

def main():
    """Dataset paths"""
    # Training path
    tr_path = '../data/train.csv'

    # Test path
    te_path = '../data/test.csv'

    """Start by loading the datasets"""
    ytr, xtr, _ = load_csv_data(tr_path, zero_one = True)

    """Median imputation"""
    xtr[xtr == -999] = np.nan
    xtr_median = np.nanmedian(xtr, axis=0)
    xtr = np.where(np.isnan(xtr), xtr_median * np.ones(xtr.shape), xtr)

    """Data augmentation"""
    """Augment with: sin/cos with periods up to trig_degree
                     polynomial expansion up to poly_degree
                     log if log is true
                     1/x if inv is true
    """
    trig_degree, poly_degree, log, inv = 3, 3, True, True
    augmented_xtr = augment_dataset(xtr[:,:29],trig_degree, poly_degree, log, inv, verbose = True)
    

if __name__ == '__main__':
    main()

