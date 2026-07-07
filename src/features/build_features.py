"""
Feature engineering.

Your original notebook only scaled `Amount`. That's a reasonable start,
but the classic Kaggle dataset rewards a few extra engineered features
that consistently improve recall on the fraud class:

  * Time_hour        - transaction hour of day (fraud clusters at odd hours)
  * Time_day         - which of the two days in the dataset (helps the
                        model separate short-term drift)
  * Amount_log       - log1p(Amount) tames the extreme right skew
  * scaled_amount     - StandardScaler applied to Amount (kept from your work)
  * scaled_time       - StandardScaler applied to Time (V1-V28 are already
                        PCA components, already scaled, so we leave them)

We fit the scalers on the TRAINING split only and persist them, so the
exact same transformation is replayed at inference time (in the API) -
avoiding train/serve skew, a very common real-world bug.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import AMOUNT_COL, SCALER_PATH, TIME_COL


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive hour-of-day and day-index from the `Time` column (seconds
    elapsed since the first transaction in the dataset)."""
    df = df.copy()
    seconds_in_day = 24 * 60 * 60
    df["Time_hour"] = (df[TIME_COL] % seconds_in_day) // 3600
    df["Time_day"] = (df[TIME_COL] // seconds_in_day).astype(int)
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a log-transformed amount to reduce the effect of extreme outliers."""
    df = df.copy()
    df["Amount_log"] = np.log1p(df[AMOUNT_COL])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature-engineering steps (order matters: time features
    before scaling)."""
    df = add_time_features(df)
    df = add_amount_features(df)
    return df


def fit_scalers(df: pd.DataFrame) -> dict[str, StandardScaler]:
    """Fit StandardScalers for Amount/Amount_log/Time on the TRAIN split."""
    scalers = {}
    for col in [AMOUNT_COL, "Amount_log", TIME_COL]:
        scaler = StandardScaler()
        scaler.fit(df[[col]])
        scalers[col] = scaler
    return scalers


def apply_scalers(df: pd.DataFrame, scalers: dict[str, StandardScaler]) -> pd.DataFrame:
    """Apply previously-fitted scalers, adding `scaled_*` columns and
    dropping the raw Amount/Time to avoid duplicate/leaky signal."""
    df = df.copy()
    for col, scaler in scalers.items():
        df[f"scaled_{col.lower()}"] = scaler.transform(df[[col]])
    df = df.drop(columns=[AMOUNT_COL, TIME_COL])
    return df


def save_scalers(scalers: dict[str, StandardScaler], path=SCALER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scalers, path)


def load_scalers(path=SCALER_PATH) -> dict[str, StandardScaler]:
    return joblib.load(path)


def build_training_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Full feature pipeline used at training time. Scalers are fit on
    train only, then applied to both splits to avoid leakage."""
    train_df = engineer_features(train_df)
    test_df = engineer_features(test_df)

    scalers = fit_scalers(train_df)
    train_df = apply_scalers(train_df, scalers)
    test_df = apply_scalers(test_df, scalers)

    save_scalers(scalers)
    return train_df, test_df


def build_inference_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature pipeline used by the API at prediction time — loads the
    scalers persisted during training instead of re-fitting them."""
    scalers = load_scalers()
    df = engineer_features(df)
    df = apply_scalers(df, scalers)
    return df
