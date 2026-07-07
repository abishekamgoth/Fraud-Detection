"""
Streamlit dashboard for the Fraud Detection project.

* Upload a CSV of transactions (Time, V1..V28, Amount) -> get fraud
  probabilities and flags back, downloadable as CSV.
* Single-transaction form for a quick manual check with a SHAP
  explanation of the top contributing features.
* Model leaderboard tab, reading `models/leaderboard.csv` produced by
  `src/models/train.py`, so the dashboard doubles as a lightweight
  experiment-comparison view without needing to open MLflow.

Run locally:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR
from src.explainability.shap_explain import build_explainer, explain_single_prediction
from src.features.build_features import build_inference_features
from src.models.predict import FraudPredictor

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
st.title("💳 Credit Card Fraud Detection Dashboard")


@st.cache_resource
def get_predictor():
    try:
        return FraudPredictor()
    except FileNotFoundError:
        return None


predictor = get_predictor()
if predictor is None:
    st.warning(
        "No trained model found yet. Run `python -m src.models.train` to "
        "produce `models/best_model.joblib`, then reload this page."
    )

tab_batch, tab_single, tab_leaderboard = st.tabs(
    ["📄 Batch CSV Scoring", "🔍 Single Transaction", "🏆 Model Leaderboard"]
)

with tab_batch:
    st.subheader("Upload a CSV of transactions")
    uploaded = st.file_uploader("CSV with columns: Time, V1..V28, Amount", type=["csv"])
    if uploaded is not None and predictor is not None:
        raw_df = pd.read_csv(uploaded)
        with st.spinner("Scoring transactions..."):
            results = predictor.predict(raw_df)
            combined = pd.concat([raw_df.reset_index(drop=True), results], axis=1)

        fraud_count = int(combined["is_fraud"].sum())
        col1, col2, col3 = st.columns(3)
        col1.metric("Transactions scored", len(combined))
        col2.metric("Flagged as fraud", fraud_count)
        col3.metric("Fraud rate", f"{100 * fraud_count / len(combined):.3f}%")

        fig = px.histogram(combined, x="fraud_probability", nbins=50, title="Fraud probability distribution")
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(combined.sort_values("fraud_probability", ascending=False), use_container_width=True)
        st.download_button(
            "Download scored CSV",
            combined.to_csv(index=False).encode("utf-8"),
            file_name="scored_transactions.csv",
            mime="text/csv",
        )

with tab_single:
    st.subheader("Score one transaction manually")
    with st.form("single_transaction_form"):
        cols = st.columns(4)
        time_val = cols[0].number_input("Time (seconds)", value=0.0)
        amount_val = cols[1].number_input("Amount", value=0.0, min_value=0.0)
        v_values = {}
        for i in range(1, 29):
            v_values[f"V{i}"] = cols[i % 4].number_input(f"V{i}", value=0.0, format="%.4f")
        submitted = st.form_submit_button("Predict")

    if submitted and predictor is not None:
        row = {"Time": time_val, "Amount": amount_val, **v_values}
        df = pd.DataFrame([row])
        result = predictor.predict(df).iloc[0]

        st.metric("Fraud probability", f"{result['fraud_probability']:.4f}")
        if result["is_fraud"]:
            st.error(f"⚠️ Flagged as FRAUD (threshold={result['threshold_used']:.2f})")
        else:
            st.success(f"✅ Looks genuine (threshold={result['threshold_used']:.2f})")

        features = build_inference_features(df)
        features = features[predictor.model.feature_names_in_]
        explainer = build_explainer(predictor.model, features)
        contributions = explain_single_prediction(explainer, features)
        top10 = dict(list(contributions.items())[:10])

        st.subheader("Why this prediction? (SHAP contributions)")
        contrib_df = pd.DataFrame({"feature": top10.keys(), "impact": top10.values()})
        fig = px.bar(contrib_df, x="impact", y="feature", orientation="h", title="Top feature contributions")
        st.plotly_chart(fig, use_container_width=True)

with tab_leaderboard:
    st.subheader("Model comparison leaderboard")
    leaderboard_path = MODELS_DIR / "leaderboard.csv"
    if leaderboard_path.exists():
        leaderboard = pd.read_csv(leaderboard_path).sort_values("pr_auc", ascending=False)
        st.dataframe(leaderboard, use_container_width=True)
        fig = px.bar(
            leaderboard,
            x="model",
            y="pr_auc",
            color="strategy",
            barmode="group",
            title="PR-AUC by model and imbalance strategy",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run `python -m src.models.train` to generate the leaderboard.")
