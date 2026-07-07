"""
Inference helpers shared by the FastAPI app and the Streamlit dashboard.

Loading the model + threshold once and reusing it avoids the classic
"reload the pickle on every request" performance bug.
"""

from __future__ import annotations

import json

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, THRESHOLD_PATH
from src.features.build_features import build_inference_features


class FraudPredictor:
    def __init__(self, model_path=BEST_MODEL_PATH, threshold_path=THRESHOLD_PATH):
        self.model = joblib.load(model_path)
        with open(threshold_path) as f:
            self.threshold = json.load(f)["threshold"]

    def predict(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """raw_df must contain Time, V1..V28, Amount (no Class column)."""
        features = build_inference_features(raw_df)
        # Ensure column order matches what the model was trained on
        features = features[self.model.feature_names_in_]
        probabilities = self.model.predict_proba(features)[:, 1]
        predictions = (probabilities >= self.threshold).astype(int)

        return pd.DataFrame(
            {
                "fraud_probability": probabilities,
                "is_fraud": predictions,
                "threshold_used": self.threshold,
            }
        )
