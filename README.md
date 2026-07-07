# 💳 Credit Card Fraud Detection — Production ML Pipeline

[![CI](https://github.com/<your-username>/<your-repo>/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/<your-repo>/actions)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end, production-style fraud detection system built on the classic
[Kaggle Credit Card Fraud dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud):
model comparison, hyperparameter tuning, explainability, a real-time
prediction API, an analyst-facing dashboard, and full MLOps tooling
(experiment tracking, data versioning, CI/CD, containerization).

> This project started as a learning notebook (preserved in
> [`notebooks/01_original_eda_logreg.ipynb`](notebooks/01_original_eda_logreg.ipynb))
> and was refactored into a modular, testable, deployable system. See
> [What Changed & Why](#-what-changed--why-original-notebook--this-repo) for a
> breakdown of every upgrade.

---

## 📌 Business Problem

Credit card fraud costs issuers billions of dollars a year. The core
tension for any fraud model is asymmetric cost:

| Outcome | Business impact |
|---|---|
| **False Negative** (missed fraud) | Direct financial loss, chargeback, reputational damage |
| **False Positive** (genuine transaction flagged) | Customer friction, manual review cost, potential churn |

Because missing fraud is typically far more expensive than a false alarm,
**this project optimizes for recall on the fraud class** while keeping
precision high enough to be operationally usable — and picks the decision
threshold that **minimizes expected business cost**, not just accuracy
(which is meaningless on a dataset that's 99.83% genuine transactions).

---

## 🏗️ Architecture

```
                    ┌──────────────────────┐
                    │   creditcard.csv      │
                    │   (DVC-tracked)       │
                    └──────────┬───────────┘
                               ▼
                    ┌──────────────────────┐
                    │  Preprocessing &      │
                    │  Feature Engineering  │
                    └──────────┬───────────┘
                               ▼
        ┌───────────────────────────────────────────┐
        │   Model Comparison (5 models × 3 imbalance  │
        │   strategies) tracked in MLflow             │
        │   LogReg · RandomForest · XGBoost ·         │
        │   LightGBM · CatBoost                       │
        │   class_weight · SMOTE · ADASYN             │
        └──────────────────┬──────────────────────────┘
                            ▼
                ┌───────────────────────┐
                │ Optuna Hyperparameter  │
                │ Tuning (best combo)    │
                └───────────┬───────────┘
                            ▼
                ┌───────────────────────┐
                │ Business-cost-based    │
                │ Threshold Optimization │
                └───────────┬───────────┘
                            ▼
        ┌───────────────────┴────────────────────┐
        ▼                                        ▼
┌───────────────────┐                 ┌───────────────────────┐
│  FastAPI service    │                 │  Streamlit Dashboard   │
│  /predict            │◄───────────────┤  CSV upload, single-tx │
│  /predict/batch       │                 │  scoring, SHAP charts, │
│  /explain (SHAP)      │                 │  leaderboard view      │
└───────────────────┘                 └───────────────────────┘
        ▲
        │  Docker Compose
        │
┌────────────────────┐
│  GitHub Actions CI    │
│  lint → test → build  │
└────────────────────┘
```

---

## ✨ Key Features

- **5-model comparison** (Logistic Regression, Random Forest, XGBoost,
  LightGBM, CatBoost) × **3 imbalance strategies** (class weighting, SMOTE,
  ADASYN), all tracked and compared in MLflow.
- **Optuna** Bayesian hyperparameter search on the best-performing combination.
- **Business-cost-based threshold optimization** — not just "0.5 by default."
- **SHAP explainability** for both global feature importance and per-prediction
  breakdowns, exposed via the API and dashboard.
- **FastAPI** service with `/predict`, `/predict/batch`, and `/explain`
  endpoints, input validation via Pydantic, and OpenAPI docs at `/docs`.
- **Streamlit dashboard** for non-technical stakeholders: CSV batch scoring,
  a manual single-transaction form, and a live model leaderboard.
- **MLflow** experiment tracking + model registry.
- **DVC** pipeline (`dvc.yaml`) for reproducible data versioning.
- **Dockerized** (API + dashboard services via `docker-compose`).
- **CI/CD** via GitHub Actions: lint → smoke-test pipeline → unit tests → Docker build.

---

## 📁 Project Structure

```
├── api/                    # FastAPI service
│   ├── main.py
│   └── schemas.py
├── dashboard/               # Streamlit app
│   └── app.py
├── data/
│   ├── raw/                # creditcard.csv goes here (DVC/git-ignored)
│   └── processed/          # train/test splits (generated)
├── models/                  # trained artifacts (generated, git-ignored)
├── notebooks/
│   └── 01_original_eda_logreg.ipynb   # your original work, preserved
├── src/
│   ├── config.py            # single source of truth for paths & constants
│   ├── data/                 # loading + train/test splitting
│   ├── features/             # feature engineering + imbalance handling
│   ├── models/                # model factory, training, tuning, inference
│   ├── evaluation/            # metrics, curves, threshold optimization
│   └── explainability/        # SHAP
├── scripts/
│   ├── generate_sample_data.py  # synthetic data for CI / first run
│   └── run_pipeline.py           # split -> train -> tune -> save, end to end
├── tests/                    # pytest unit tests
├── .github/workflows/ci.yml    # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
└── requirements.txt
```

---

## 🚀 Quickstart

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv && source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the data

**Option A — real dataset (recommended for real results):**
Download `creditcard.csv` from
[Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it at
`data/raw/creditcard.csv`. If you're using DVC with a configured remote:

```bash
dvc pull
```

**Option B — synthetic smoke-test data** (no download needed, used by CI):

```bash
python scripts/generate_sample_data.py
```

### 3. Run the full pipeline (split → train → compare → tune → save)

```bash
python scripts/run_pipeline.py
# or, for a fast sanity check without the full model/strategy grid + Optuna:
python scripts/run_pipeline.py --quick
```

This produces:
- `models/best_model.joblib` — the production model
- `models/scaler.joblib` — fitted feature scalers
- `models/decision_threshold.json` — business-cost-optimal threshold
- `models/leaderboard.csv` — every model × strategy combination's metrics

### 4. Explore experiments in MLflow

```bash
mlflow ui
# open http://localhost:5000
```

### 5. Serve predictions with FastAPI

```bash
uvicorn api.main:app --reload --port 8000
# Swagger docs: http://localhost:8000/docs
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 406, "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 4.0, "V5": -0.52, "V6": -1.43, "V7": -2.54, "V8": 1.39, "V9": -2.77, "V10": -2.77, "V11": 3.20, "V12": -2.90, "V13": -0.60, "V14": -4.29, "V15": 0.39, "V16": -1.14, "V17": -2.83, "V18": -0.02, "V19": 0.42, "V20": 0.13, "V21": 0.52, "V22": -0.04, "V23": -0.47, "V24": 0.32, "V25": 0.04, "V26": 0.18, "V27": 0.26, "V28": -0.14, "Amount": 0.0}'
```

### 6. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

### 7. Or run everything in Docker

```bash
docker compose up --build
# API:        http://localhost:8000/docs
# Dashboard:  http://localhost:8501
```

---

## 📊 Results

*(Populate this table after running `python scripts/run_pipeline.py` on the
real dataset — the pipeline writes `models/leaderboard.csv` with these exact
columns.)*

| Model | Imbalance Strategy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| XGBoost | SMOTE | — | — | — | — | — |
| LightGBM | class_weight | — | — | — | — | — |
| CatBoost | ADASYN | — | — | — | — | — |
| Random Forest | SMOTE | — | — | — | — | — |
| Logistic Regression | class_weight | 0.84 | 0.65 | — | 0.94 | — |

*The Logistic Regression row reflects your original notebook's baseline
result (ROC-AUC 0.94), included here for a before/after comparison.*

**Chosen decision threshold:** picked by
`find_best_threshold_by_cost()` in `src/evaluation/evaluate.py`, using the
cost assumptions in `src/config.py`
(`COST_FALSE_NEGATIVE=500`, `COST_FALSE_POSITIVE=5` — adjust to your real
business numbers).

---

## 🧠 Explainability

Every prediction from `/explain` (API) or the "Single Transaction" tab
(dashboard) returns the top SHAP feature contributions, so a fraud analyst
can see *why* a transaction was flagged instead of trusting a black-box score.

---

## 🧪 Testing & CI

```bash
pytest tests/ -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs on every push/PR:
1. Lint with `ruff`
2. Generate synthetic data (no Kaggle credentials needed in CI)
3. Run the pipeline in `--quick` mode as a smoke test
4. Run the full `pytest` suite
5. Build the Docker image

---

## ☁️ Deployment

### Render
1. Push this repo to GitHub.
2. On [Render](https://render.com), create a **Web Service** from the repo.
3. Environment: **Docker**. Render will build from the included `Dockerfile`.
4. Set the start command to the API (default `CMD` in the Dockerfile) for
   the API service, and create a second Render service pointing at the
   dashboard command (`streamlit run dashboard/app.py --server.port=$PORT
   --server.address=0.0.0.0`) if you want the dashboard deployed too.
5. Make sure a trained `models/best_model.joblib` is either committed via
   Git LFS/DVC-pull-on-build, or generated by a Render build/deploy hook
   running `python scripts/run_pipeline.py`.

### Hugging Face Spaces
1. Create a new Space, SDK = **Docker**.
2. Push this repo (Spaces reads the root `Dockerfile` directly).
3. Add a `README.md` YAML header block required by Spaces (title, emoji,
   `sdk: docker`, `app_port: 8000`) if deploying the API, or set `app_port:
   8501` for the Streamlit dashboard.
4. As with Render, ensure the model artifact exists at build/runtime.

---

## 🔮 Future Improvements

- Add streaming ingestion (Kafka) for true real-time scoring instead of
  request/response batch calls.
- Add drift monitoring (e.g. Evidently AI) to detect when the fraud
  pattern shifts and retraining is needed.
- A/B test the cost-optimized threshold against the current production
  threshold before fully cutting over.
- Extend feature engineering with entity-level aggregates (e.g. rolling
  spend per card) once card/customer IDs are available — the current
  Kaggle dataset is fully anonymized/PCA'd, which caps how far feature
  engineering can go.
- Add model monitoring/alerting on live precision-recall degradation.

---

## 🧑‍💻 What Changed & Why (Original Notebook → This Repo)

| Area | Before | After |
|---|---|---|
| Code organization | Single notebook | Modular `src/` package, tested and reusable |
| Models | Logistic Regression only | 5 models × 3 imbalance strategies, compared systematically |
| Imbalance handling | None (implicit) | class_weight, SMOTE, ADASYN, compared head-to-head |
| Hyperparameters | Library defaults | Optuna-tuned on the winning model |
| Threshold | Manually tried 0.3 | Business-cost-optimized threshold search |
| Feature engineering | Scaled `Amount` only | + `Amount_log`, `Time_hour`, `Time_day`, leak-free scaler persistence |
| Explainability | None | SHAP global + per-prediction |
| Experiment tracking | None | MLflow (params, metrics, artifacts, model registry) |
| Serving | None | FastAPI (`/predict`, `/predict/batch`, `/explain`) |
| UI | None | Streamlit dashboard |
| Reproducibility | None | DVC pipeline, pinned `requirements.txt` |
| Deployment | None | Dockerfile, docker-compose, Render/HF Spaces guide |
| Quality gates | None | pytest suite + GitHub Actions CI |

---

## 📄 License

MIT — see [LICENSE](LICENSE).
