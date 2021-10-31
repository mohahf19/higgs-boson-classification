import numpy as np
from helpers import *
from implementations import *
import os

"""We are dealing with divide by zeros in our code
   Hence we are disabling the warning error
"""
np.seterr(divide='ignore')

def main():
    cross_validate = False
    augment_the_data = True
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

    if cross_validate:
        """Cross validation for accuracy and loss"""
        num_folds = 4
        val_accuracies, val_losses = [],[]
        val_predictions = 0 * ytr

        print('Starting cross validatoion!')
        indices = build_k_indices(ytr, num_folds)
        for k in range(num_folds):
            print('Working on cross-val number', k)
            val_ind, tr_ind = indices[k, :], np.delete(
                indices, k, axis=0).flatten()
            ws, losses, means, stds, preds = train_model(ytr[tr_ind], xtr[tr_ind,:],
                                            feature_augmentation = augment_the_data)
            val_losses.append(add_losses(losses))
            temp_predictions = predict_model(
                xtr[val_ind, :], ws, means, stds, feature_augmentation=augment_the_data)
            temp_predictions[temp_predictions == -1] = 0
            val_accuracies.append(accuracy_metric(ytr[val_ind], temp_predictions))
            val_predictions[val_ind] = temp_predictions
        
        print('Validation losses:', val_losses)
        print('Average val. loss:', np.mean(val_losses))
        print('Validation accuracies:', val_accuracies)
        print('Average val. accuracies:', np.mean(val_accuracies))
        print('Major accuracy:', accuracy_metric(ytr, val_predictions))

        
    """Now train the final model on the entire train data"""


    """Training the model"""
    ws, losses, means, stds, preds = train_model(ytr, xtr, feature_augmentation = augment_the_data)
    print('accuracy:', accuracy_metric(ytr, preds))
    
    print('Loss is:', add_losses(losses))

    """Load the test set"""
    _, xte, test_ids = load_csv_data(te_path)

    """Impute test set"""
    xte[xte == -999] = np.nan
    xte = np.where(np.isnan(xte), xtr_median * np.ones(xte.shape), xte)

    predictions = predict_model(
        xte, ws, means, stds, feature_augmentation=augment_the_data)

    create_csv_submission(test_ids, predictions, 'code_to_submit/submissions/test.csv')

if __name__ == '__main__':
    main()

