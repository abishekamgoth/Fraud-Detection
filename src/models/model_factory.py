"""
Model factory: builds each candidate model given a set of
hyperparameters and the imbalance strategy in use (so tree models get
`scale_pos_weight` / `class_weight` wired up automatically when the
"class_weight" strategy is selected).
"""

from __future__ import annotations

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.features.imbalance import get_class_weight, get_scale_pos_weight


def build_model(name: str, imbalance_strategy: str, y_train, params: dict | None = None):
    """Return an unfitted estimator for `name`, wired up for the given
    imbalance strategy.

    Parameters
    ----------
    name : one of config.MODEL_NAMES
    imbalance_strategy : one of config.IMBALANCE_STRATEGIES
    y_train : training labels, used to compute class weights when needed
    params : optional hyperparameter overrides (e.g. from Optuna)
    """
    params = dict(params or {})
    use_weight = imbalance_strategy == "class_weight"

    if name == "logistic_regression":
        if use_weight:
            params.setdefault("class_weight", "balanced")
        params.setdefault("max_iter", 1000)
        return LogisticRegression(random_state=RANDOM_STATE, **params)

    if name == "random_forest":
        if use_weight:
            params.setdefault("class_weight", "balanced")
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)

    if name == "xgboost":
        if use_weight:
            params.setdefault("scale_pos_weight", get_scale_pos_weight(y_train))
        params.setdefault("eval_metric", "aucpr")
        return XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            use_label_encoder=False,
            **params,
        )

    if name == "lightgbm":
        if use_weight:
            params.setdefault("class_weight", "balanced")
        return LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params)

    if name == "catboost":
        if use_weight:
            weights = get_class_weight(y_train)
            params.setdefault("class_weights", [weights[0], weights[1]])
        return CatBoostClassifier(
            random_state=RANDOM_STATE,
            verbose=False,
            **params,
        )

    raise ValueError(f"Unknown model name: {name}")
