"""
Evaluation utilities.

Extends what you already had (confusion matrix, classification report,
ROC-AUC, manual threshold trial at 0.3) into reusable, testable
functions, and adds:

  * PR-AUC (average precision) - the metric that actually matters most
    on a ~0.17% positive-rate dataset; ROC-AUC can look great even for
    a mediocre fraud model because true negatives dominate.
  * Business-cost-based threshold optimisation - instead of eyeballing
    0.3 vs 0.5, we scan all thresholds and pick the one that minimises
    expected cost = FN * cost_fn + FP * cost_fp, using the cost
    assumptions in config.py. This is the kind of justification an
    interviewer will want to hear ("why 0.3 and not 0.5?").
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Compute the full metric suite at a given decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def classification_report_text(y_true, y_prob, threshold: float = 0.5) -> str:
    y_pred = (y_prob >= threshold).astype(int)
    return classification_report(y_true, y_pred, digits=4)


def get_roc_curve(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return fpr, tpr, thresholds


def get_pr_curve(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    return precision, recall, thresholds


def find_best_threshold_by_f1(y_true, y_prob) -> float:
    """Simple alternative: threshold that maximises F1 on the fraud class."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = np.argmax(f1_scores[:-1])  # last point has no matching threshold
    return float(thresholds[best_idx])


def find_best_threshold_by_cost(
    y_true,
    y_prob,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> dict:
    """Scan candidate thresholds and return the one minimising expected
    business cost = FN * cost_fn + FP * cost_fp.

    This directly answers "should we use 0.5 or 0.3?" with a number a
    business stakeholder can sanity-check, instead of a rule of thumb.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best = {"threshold": 0.5, "cost": np.inf}

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = fn * cost_fn + fp * cost_fp
        if cost < best["cost"]:
            best = {
                "threshold": float(t),
                "cost": float(cost),
                "false_negatives": int(fn),
                "false_positives": int(fp),
                "true_positives": int(tp),
                "true_negatives": int(tn),
            }
    return best
