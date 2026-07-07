"""
Main training / experimentation entry point.

For every (model x imbalance strategy) combination in config.py we:
  1. Resample the TRAIN fold only.
  2. Fit the model.
  3. Score it on the untouched TEST fold.
  4. Log params, metrics, and artifacts (ROC curve, PR curve, confusion
     matrix, the model itself) to MLflow.

The best combination (ranked by PR-AUC, the right metric for this
imbalance level) is then re-tuned with Optuna, refit, and registered
as the production model (`models/best_model.joblib`) together with
its business-cost-optimised decision threshold.

Usage:
    python -m src.models.train                # full comparison + tuning
    python -m src.models.train --quick         # skip Optuna, smaller CV
"""

from __future__ import annotations

import argparse
import json
import logging

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    IMBALANCE_STRATEGIES,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_NAMES,
    MODELS_DIR,
    TARGET_COL,
    THRESHOLD_PATH,
)
from src.data.preprocess import load_splits, run_split_pipeline
from src.evaluation.evaluate import compute_metrics, find_best_threshold_by_cost, get_pr_curve, get_roc_curve
from src.features.build_features import build_training_features
from src.features.imbalance import resample
from src.models.model_factory import build_model
from src.models.tune import tune_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _log_curves(y_test, y_prob, run_tag: str):
    fpr, tpr, _ = get_roc_curve(y_test, y_prob)
    precision, recall, _ = get_pr_curve(y_test, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")

    axes[1].plot(recall, precision)
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")

    fig.tight_layout()
    path = MODELS_DIR / f"curves_{run_tag}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    mlflow.log_artifact(str(path))


def run_experiment(quick: bool = False, n_trials: int = 20):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    try:
        train_df, test_df = load_splits()
    except FileNotFoundError:
        train_df, test_df = run_split_pipeline()

    train_df, test_df = build_training_features(train_df, test_df)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    results = []

    for model_name in MODEL_NAMES:
        for strategy in IMBALANCE_STRATEGIES:
            run_tag = f"{model_name}__{strategy}"
            with mlflow.start_run(run_name=run_tag):
                mlflow.log_param("model", model_name)
                mlflow.log_param("imbalance_strategy", strategy)

                X_res, y_res = resample(X_train, y_train, strategy)
                model = build_model(model_name, strategy, y_res)
                model.fit(X_res, y_res)

                y_prob = model.predict_proba(X_test)[:, 1]
                metrics = compute_metrics(y_test, y_prob, threshold=0.5)

                mlflow.log_metrics(
                    {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
                )
                _log_curves(y_test, y_prob, run_tag)
                mlflow.sklearn.log_model(model, artifact_path="model")

                logger.info(
                    "%-25s | PR-AUC=%.4f | ROC-AUC=%.4f | Recall=%.4f | Precision=%.4f",
                    run_tag,
                    metrics["pr_auc"],
                    metrics["roc_auc"],
                    metrics["recall"],
                    metrics["precision"],
                )

                results.append({"model": model_name, "strategy": strategy, **metrics})

            if quick:
                break
        if quick:
            break

    leaderboard = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    leaderboard.to_csv(MODELS_DIR / "leaderboard.csv", index=False)
    logger.info("\n%s", leaderboard[["model", "strategy", "pr_auc", "roc_auc", "recall", "precision"]].to_string(index=False))

    best_row = leaderboard.iloc[0]
    best_model_name, best_strategy = best_row["model"], best_row["strategy"]
    logger.info("Best combination: %s / %s -> tuning with Optuna", best_model_name, best_strategy)

    with mlflow.start_run(run_name=f"BEST__{best_model_name}__{best_strategy}__tuned"):
        best_params, val_pr_auc = tune_model(
            best_model_name, best_strategy, X_train, y_train, n_trials=(5 if quick else n_trials)
        )
        mlflow.log_params(best_params)
        mlflow.log_metric("val_pr_auc", val_pr_auc)

        X_res, y_res = resample(X_train, y_train, best_strategy)
        final_model = build_model(best_model_name, best_strategy, y_res, best_params)
        final_model.fit(X_res, y_res)

        y_prob = final_model.predict_proba(X_test)[:, 1]
        final_metrics = compute_metrics(y_test, y_prob, threshold=0.5)
        best_threshold_info = find_best_threshold_by_cost(y_test, y_prob)

        mlflow.log_metrics({k: v for k, v in final_metrics.items() if isinstance(v, (int, float))})
        mlflow.log_metric("optimal_threshold", best_threshold_info["threshold"])
        mlflow.sklearn.log_model(final_model, artifact_path="model", registered_model_name="fraud-detector")

        joblib.dump(final_model, BEST_MODEL_PATH)
        with open(THRESHOLD_PATH, "w") as f:
            json.dump(best_threshold_info, f, indent=2)

        logger.info("Saved production model -> %s", BEST_MODEL_PATH)
        logger.info("Business-optimal threshold -> %s", best_threshold_info)

    return leaderboard, best_threshold_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a fast single model x strategy smoke test")
    parser.add_argument("--n-trials", type=int, default=20)
    args = parser.parse_args()
    run_experiment(quick=args.quick, n_trials=args.n_trials)
