# Higgs boson classification with NumPy

Find Higgs boson decay events in simulated ATLAS collision data, using only NumPy: no scikit-learn, no deep learning.

This was project 1 of EPFL's Machine Learning course (CS-433), fall 2021, by Mohamad Fakhouri, [@Oisin-M](https://github.com/Oisin-M) and [@NadaKhaled13](https://github.com/NadaKhaled13). <!-- replace the handles with full names if the teammates agree -->

## Results

| Model | 4-fold validation accuracy |
|---|---|
| One logistic regression on all features | 75.0% |
| Feature selection model | 74.4% |
| **8 split models with feature augmentation (final)** | **83.4%** |

<!-- add the leaderboard score of the final submission, from the report -->

## How it works

1. **Impute** missing values (`-999`) with the training median.
2. **Split** the data into 8 groups by `PRI_jet_num` (0 to 3) and by whether the Higgs mass estimate is defined. Each group has its own set of valid features, so each gets its own model.
3. **Augment** the features of each group with polynomial terms up to degree 3, sine and cosine terms, and log terms, then standardize them.
4. **Train** a regularized logistic regression per group with gradient descent, written from scratch in `implementations.py`.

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
