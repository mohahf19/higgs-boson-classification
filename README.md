# Higgs boson classification with NumPy

Find Higgs boson decay events in simulated ATLAS collision data, using only NumPy: no scikit-learn, no deep learning.

This was project 1 of EPFL's Machine Learning course (CS-433), fall 2021, by Nada Alghamdi ([@NadaKhaled13](https://github.com/NadaKhaled13)), Oisín Morrison ([@Oisin-M](https://github.com/Oisin-M)) and Mohamad Fakhouri.

## Results

| Model | 4-fold validation accuracy | Test accuracy (AIcrowd) |
|---|---|---|
| Logistic regression, no feature augmentation | 75.0% | 75.1% |
| Feature selection model | 74.4% | 82.3% |
| Logistic regression with feature augmentation | 83.4% | 83.5% |
| **8 split models with feature augmentation (final)** | **83.6%** | **83.9%** |

Both of our models placed in the top 5% on the course's AIcrowd leaderboard.

## How it works

1. **Impute** missing values (`-999`) with the training median, then standardize each feature.
2. **Split** the data into 8 groups: first on `DER_mass_transverse_met_lep` (at 28, close to its median), then on each value of `PRI_jet_num` (0 to 3). Each group gets its own model.
3. **Augment** the features of each group with polynomials and sines and cosines up to degree 3, logarithms and pairwise products (697 features in total).
4. **Train** a logistic regression per group with full-batch gradient descent, written from scratch in `implementations.py`.

![Effect of L1 and L2 regularization on the weights](notebooks/figs/l1_vs_l2_weights.jpg)

## Run it

Download `train.csv` and `test.csv` from the challenge on AIcrowd into `data/`, then run:

```
python code_to_submit/run.py
```

This trains the final model and writes the predictions to `code_to_submit/submissions/test.csv`.

## Files

- `code_to_submit/run.py`: trains the final model and writes the submission.
- `code_to_submit/implementations.py`: least squares, ridge regression and (regularized) logistic regression, from scratch.
- `code_to_submit/helpers.py`: data splitting, feature augmentation and cross-validation.
- `code_to_submit/*.ipynb`: data exploration, class weights and the feature selection model.
- `notebooks/`: experiments from the project.
