# Credit card fraud detection

Flag fraudulent card transactions in anonymised data from a European bank. Only 0.17% of transactions are fraud, so a model that calls everything legitimate is 99.83% accurate and useless. The real question is how many fraud cases can be caught for a given number of false alarms, and where to set that trade-off. Notebook 01 builds and tunes the model, 02 explains it with SHAP and checks its stability with cross-validation, and 03 runs a logistic-regression version on encrypted data.

## Data

- [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle), originally from Université Libre de Bruxelles (ULB). Not included in the repo.
- 284,807 transactions over two days, 492 of them fraud (0.17%).
- Features: V1-V28 are PCA components (the original features are confidential), plus Time and Amount.

## Approach

- Split: stratified 80/20 train/test (98 fraud cases in the 56,962-row test set).
- Imbalance: SMOTE on the training split only, to a 50/50 balance. The test set keeps the real 0.17% rate.
- Models: logistic regression, XGBoost and LightGBM with default settings, then a randomised search over XGBoost parameters.
- Metrics: precision, recall, F1 and ROC-AUC on the test set; average precision in notebook 02.
- Threshold: scanned from 0.10 to 0.89 and set to the value with the best F1 (0.86).
- Explainability: SHAP on the XGBoost model, globally and for single transactions.
- Stability: stratified 5-fold CV with SMOTE inside the pipeline, on a 50,000-row sample.

## Results

Test set, threshold 0.5 unless noted:

| Model | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|--------|----|---------|
| Logistic Regression | 0.058 | 0.918 | 0.109 | 0.970 |
| LightGBM | 0.500 | 0.888 | 0.640 | 0.969 |
| XGBoost | 0.731 | 0.888 | 0.802 | 0.979 |
| XGBoost, tuned parameters | 0.723 | 0.878 | 0.793 | 0.981 |
| XGBoost, threshold 0.86 (final) | 0.856 | 0.847 | 0.851 | 0.979 |

At threshold 0.86 the model catches 83 of the 98 fraud cases, flags 14 legitimate transactions and misses 15.

- Parameter tuning did not help. Moving the threshold did: precision went from 0.731 to 0.856 at the cost of 4 more missed fraud cases.
- 5-fold CV gives mean F1 0.807 ± 0.041 at threshold 0.5, close to the single-split 0.802. Per-fold precision ranges from 0.70 to 0.93, because each fold has only about 17 fraud cases.
- Average precision is 0.877 against a random baseline of 0.0017.
- SHAP ranks V14 (mean |SHAP| about 2.4) and V4 (about 2.0) well ahead of every other feature (below 0.85). Amount is not in the top 20.
- Encrypted inference (notebook 03, TenSEAL CKKS): the logistic regression score computed on encrypted features gives the same decision as plaintext for 10 of 10 test transactions, mean probability difference 0.0115, about 0.014 s per transaction.

## Limitations and next steps

- The threshold is chosen on the test set and the final metrics are reported on the same set, so F1 0.851 is optimistic. The threshold should be picked on a validation split or inside CV.
- The threshold grid in notebook 01 stopped at 0.89. Notebook 02 scans the full range with the same model and finds the best F1 at 0.98 (F1 0.860). F1 is fairly flat between 0.85 and 0.98, so the choice should come from costs, not from the F1 peak.
- F1 weighs a missed fraud and a false alarm equally. With transaction amounts and a review cost per alert, the threshold could be set to minimise expected cost.
- The Amount/Time scaler is fit on the full data before splitting, a small leak.
- SMOTE was not compared with class weighting on the original data.
- V1-V28 are anonymised, so SHAP explanations cannot be turned into reasons an investigator could act on (merchant, location, device).
- In notebook 03 only the linear score is computed under encryption; the sigmoid runs after decryption. The 10 transactions tested contain no fraud, so they show that encrypted inference matches plaintext, not how well it detects fraud.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm shap tenseal joblib
# download creditcard.csv from Kaggle into data/
jupyter notebook
```

Run the notebooks in order. Notebook 01 saves the model and threshold to `models/` and plots to `visuals/`.

## Repository structure

```
fraud-detection-analysis/
├── data/                              # creditcard.csv goes here (not tracked)
├── models/
│   ├── xgb_fraud_model.pkl            # XGBoost trained in notebook 01
│   └── optimal_threshold.pkl          # threshold 0.86
├── visuals/                           # EDA, threshold, evaluation, SHAP and PR plots
├── 01_fraud_detection.ipynb           # EDA, SMOTE, models, threshold tuning
├── 02_model_explainability.ipynb      # SHAP, cross-validation, precision-recall
├── 03_fhe_privacy_preserving.ipynb    # logistic regression on encrypted data (TenSEAL)
└── README.md
```

Yulia Vovk, Tokyo. [Kaggle](https://kaggle.com/yuliavovk) | [GitHub](https://github.com/yumilin92)
