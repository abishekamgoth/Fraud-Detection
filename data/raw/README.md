# Raw data

Place the Kaggle "Credit Card Fraud Detection" dataset here as `creditcard.csv`:
https://www.kaggle.com/mlg-ulb/creditcardfraud

This folder is DVC/Git-ignored on purpose (the file is ~150MB).
Track it with:

    dvc add data/raw/creditcard.csv
    dvc push
