import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluate import compute_metrics, find_best_threshold_by_cost


@pytest.fixture
def perfect_predictions():
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.01, 0.02, 0.03, 0.9, 0.95])
    return y_true, y_prob


def test_compute_metrics_perfect_case(perfect_predictions):
    y_true, y_prob = perfect_predictions
    metrics = compute_metrics(y_true, y_prob, threshold=0.5)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_find_best_threshold_by_cost_returns_valid_threshold(perfect_predictions):
    y_true, y_prob = perfect_predictions
    result = find_best_threshold_by_cost(y_true, y_prob, cost_fn=500, cost_fp=5)
    assert 0.0 <= result["threshold"] <= 1.0
    assert result["cost"] >= 0
