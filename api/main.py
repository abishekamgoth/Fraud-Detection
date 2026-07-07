"""
FastAPI application for real-time fraud scoring.

Endpoints
---------
GET  /health              -> liveness check for Docker/Render/K8s
POST /predict              -> single transaction -> fraud probability + flag
POST /predict/batch        -> list of transactions -> list of results
POST /explain               -> single transaction -> prediction + SHAP breakdown

Run locally:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import ExplanationResponse, PredictionResponse, Transaction
from src.explainability.shap_explain import build_explainer, explain_single_prediction
from src.models.predict import FraudPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_predictor: FraudPredictor | None = None
_explainer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor
    try:
        _predictor = FraudPredictor()
        logger.info("Model and threshold loaded successfully.")
    except FileNotFoundError:
        logger.warning(
            "No trained model found yet. Run `python -m src.models.train` first. "
            "The API will start but /predict will return 503 until a model exists."
        )
    yield


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time and batch fraud scoring with SHAP explainability.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _predictor is not None}


def _require_predictor() -> FraudPredictor:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
    return _predictor


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    predictor = _require_predictor()
    df = pd.DataFrame([transaction.model_dump()])
    result = predictor.predict(df).iloc[0]
    return PredictionResponse(
        fraud_probability=float(result["fraud_probability"]),
        is_fraud=bool(result["is_fraud"]),
        threshold_used=float(result["threshold_used"]),
    )


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(transactions: list[Transaction]):
    predictor = _require_predictor()
    df = pd.DataFrame([t.model_dump() for t in transactions])
    results = predictor.predict(df)
    return [
        PredictionResponse(
            fraud_probability=float(row["fraud_probability"]),
            is_fraud=bool(row["is_fraud"]),
            threshold_used=float(row["threshold_used"]),
        )
        for _, row in results.iterrows()
    ]


@app.post("/explain", response_model=ExplanationResponse)
def explain(transaction: Transaction):
    predictor = _require_predictor()
    df = pd.DataFrame([transaction.model_dump()])
    result = predictor.predict(df).iloc[0]

    from src.features.build_features import build_inference_features

    features = build_inference_features(df)
    features = features[predictor.model.feature_names_in_]

    global _explainer
    if _explainer is None:
        _explainer = build_explainer(predictor.model, features)

    contributions = explain_single_prediction(_explainer, features)
    top_features = dict(list(contributions.items())[:10])

    return ExplanationResponse(
        fraud_probability=float(result["fraud_probability"]),
        is_fraud=bool(result["is_fraud"]),
        threshold_used=float(result["threshold_used"]),
        top_contributing_features=top_features,
    )
