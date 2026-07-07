"""
SHAP explainability.

Two use cases are covered:
  1. Global explainability - which features drive fraud predictions
     overall (summary plot), used in the README / model card.
  2. Local explainability - "why was THIS transaction flagged?", used
     by the FastAPI endpoint and Streamlit dashboard to show a
     per-prediction explanation, which is what turns a black-box score
     into something a fraud analyst can actually act on.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import shap


def build_explainer(model, background_X):
    """Return a SHAP explainer appropriate for tree vs linear models.

    TreeExplainer is exact and fast for RF/XGBoost/LightGBM/CatBoost.
    For Logistic Regression we fall back to the model-agnostic
    LinearExplainer, which is still exact for linear models.
    """
    model_type = type(model).__name__
    if model_type in ("LogisticRegression",):
        return shap.LinearExplainer(model, background_X)
    return shap.TreeExplainer(model)


def global_summary_plot(explainer, X_sample, save_path=None):
    shap_values = explainer.shap_values(X_sample)
    # Binary classifiers from TreeExplainer sometimes return a list [class0, class1]
    values = shap_values[1] if isinstance(shap_values, list) else shap_values

    plt.figure()
    shap.summary_plot(values, X_sample, show=False)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    return values


def explain_single_prediction(explainer, X_row):
    """Return a {feature: shap_value} dict for one transaction, sorted
    by absolute impact - used by the API's `/explain` endpoint."""
    shap_values = explainer.shap_values(X_row)
    values = shap_values[1] if isinstance(shap_values, list) else shap_values
    values = values[0] if values.ndim > 1 else values

    contributions = dict(zip(X_row.columns, values.tolist()))
    return dict(sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True))
