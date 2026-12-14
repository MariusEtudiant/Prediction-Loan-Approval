# Loan approval prediction: logistic regression vs neural network (PyTorch)

Kaggle Playground Series S4E10: predict whether a loan application is approved from the
applicant's profile (income, employment, loan grade, amount, interest rate, credit history).
Both models are written in PyTorch so that they share the same training loop.

## Approach

- **Preprocessing:** outlier removal with the interquartile rule, encoding of the loan grade and
  categorical columns, normalisation.
- **Imbalance:** approved loans are the minority class; the training set is rebalanced by
  sampling and the loss is weighted (`BCEWithLogitsLoss` with `pos_weight`).
- **Models:** a logistic regression and a multilayer perceptron (layers of 128, 64 and 1 units, ReLU, dropout 0.3),
  trained with Adam and L2 regularisation; a small learning-rate search for the MLP.

## Results

| Model | Best ROC AUC (training data) |
|---|---:|
| Logistic regression | 0.895 |
| MLP | 0.939 |

The MLP captures non-linear effects the logistic regression misses. These AUCs are measured on
the training data: the notebook has no held-out validation set, so they overstate the true
performance. A stratified validation split, and the Kaggle leaderboard score, are the next step
before drawing a firmer conclusion.

## Run

```bash
pip install torch pandas numpy scikit-learn matplotlib seaborn
jupyter notebook "Loan Approval Kaggle/Projet/Projet_IA_Python.ipynb"
```

Data: [Kaggle Playground Series S4E10](https://www.kaggle.com/competitions/playground-series-s4e10),
not included. Course project, Bachelor's degree in AI (January 2025); notebook in French.
