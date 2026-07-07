"""
Hyperparameter tuning with Optuna.

Runs a Bayesian search (TPE sampler) that maximises PR-AUC (average
precision) on a held-out validation split carved out of the training
set — the test set stays untouched until the very final evaluation, to
avoid tuning-induced leakage.
"""

from __future__ import annotations

import logging

import optuna
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE
from src.features.imbalance import resample
from src.models.model_factory import build_model

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


SEARCH_SPACES = {
    "logistic_regression": lambda trial: {
        "C": trial.suggest_float("C", 1e-3, 10, log=True),
        "solver": "liblinear",
    },
    "random_forest": lambda trial: {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 4, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
    },
    "xgboost": lambda trial: {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    },
    "lightgbm": lambda trial: {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "num_leaves": trial.suggest_int("num_leaves", 15, 128),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
    },
    "catboost": lambda trial: {
        "iterations": trial.suggest_int("iterations", 100, 600, step=50),
        "depth": trial.suggest_int("depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
    },
}


def tune_model(model_name: str, imbalance_strategy: str, X_train, y_train, n_trials: int = 30):
    """Return the best hyperparameters found for `model_name` under
    `imbalance_strategy`, plus the achieved validation PR-AUC."""

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )

    def objective(trial):
        params = SEARCH_SPACES[model_name](trial)
        X_res, y_res = resample(X_tr, y_tr, imbalance_strategy)
        model = build_model(model_name, imbalance_strategy, y_res, params)
        model.fit(X_res, y_res)
        y_prob = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_prob)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info(
        "Best %s/%s params: %s (PR-AUC=%.4f)",
        model_name,
        imbalance_strategy,
        study.best_params,
        study.best_value,
    )
    return study.best_params, study.best_value
