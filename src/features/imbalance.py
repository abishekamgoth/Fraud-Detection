"""
Class-imbalance handling strategies.

The dataset is ~0.17% fraud. Three complementary strategies are
compared for every model, and the best combination (model x strategy)
is picked using PR-AUC on the untouched test set (accuracy is
meaningless here — a model predicting "genuine" for everything would
score >99.8%).

  * class_weight - reweight the loss function, no synthetic data,
                     cheapest and often surprisingly competitive.
  * SMOTE        - Synthetic Minority Oversampling: interpolates
                     between real fraud examples and their k-NN.
  * ADASYN       - like SMOTE but generates more synthetic samples in
                     regions where the minority class is harder to
                     learn (near the decision boundary).

IMPORTANT: resampling is applied to the TRAINING fold only, inside the
CV loop / right before `.fit()`, never to the test set - otherwise
synthetic fraud "leaks" information about the test fraud pattern into
training and the reported recall would be optimistic and wrong.
"""

from __future__ import annotations

import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE

from src.config import RANDOM_STATE


def get_class_weight(y: pd.Series) -> dict:
    """Return sklearn-style {class: weight} inversely proportional to
    class frequency, for models that accept `class_weight`/`scale_pos_weight`."""
    counts = y.value_counts()
    n_total = len(y)
    n_classes = len(counts)
    weights = {cls: n_total / (n_classes * count) for cls, count in counts.items()}
    return weights


def get_scale_pos_weight(y: pd.Series) -> float:
    """XGBoost/LightGBM/CatBoost expect a single scalar
    (negative_count / positive_count) instead of a dict."""
    negative = (y == 0).sum()
    positive = (y == 1).sum()
    return negative / positive


def apply_smote(X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE):
    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X, y)


def apply_adasyn(X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE):
    adasyn = ADASYN(random_state=random_state)
    return adasyn.fit_resample(X, y)


def resample(X: pd.DataFrame, y: pd.Series, strategy: str, random_state: int = RANDOM_STATE):
    """Dispatch helper used by the training loop.

    strategy == "class_weight" returns X, y unchanged (the weighting is
    applied inside the model itself, not on the data).
    """
    if strategy == "class_weight":
        return X, y
    if strategy == "smote":
        return apply_smote(X, y, random_state)
    if strategy == "adasyn":
        return apply_adasyn(X, y, random_state)
    raise ValueError(f"Unknown imbalance strategy: {strategy}")
