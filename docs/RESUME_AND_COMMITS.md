# Resume Bullets & Git Commit Messages

## Resume Bullet Points

Pick 3–5 depending on the role (Data Scientist vs ML Engineer emphasis noted).

- Built and deployed an end-to-end fraud detection system on highly
  imbalanced transaction data (0.17% positive rate), comparing 5 model
  families (Logistic Regression, Random Forest, XGBoost, LightGBM,
  CatBoost) across 3 imbalance-handling strategies (class weighting,
  SMOTE, ADASYN), tracked via MLflow.
- Applied Optuna Bayesian hyperparameter optimization to the best-performing
  model, improving PR-AUC over library defaults.
- Designed a business-cost-based decision threshold optimizer that
  balances false-negative (missed fraud) and false-positive (customer
  friction) costs, replacing a fixed 0.5 threshold with a data-driven one.
- Implemented SHAP-based explainability at both the global (feature
  importance) and per-prediction level, exposed via API/dashboard so
  fraud analysts can audit individual decisions. *(ML Engineer emphasis:
  "...productionized via a dedicated `/explain` FastAPI endpoint.")*
- Shipped a production-grade FastAPI microservice (`/predict`,
  `/predict/batch`, `/explain`) with Pydantic input validation and
  automatic OpenAPI documentation, containerized with Docker and
  orchestrated via docker-compose alongside a Streamlit analyst dashboard.
- Set up CI/CD with GitHub Actions (lint → pipeline smoke test → unit
  tests → Docker build) and reproducible data/pipeline versioning with DVC,
  reducing "works on my machine" risk.
- Refactored an exploratory Jupyter notebook into a modular, unit-tested
  Python package (`src/`), improving maintainability and enabling
  automated experiment comparison instead of manual reruns.

## Suggested Git Commit Sequence

If you want the repo history to *tell the story* of the upgrade (great for
interviews — "walk me through your commit history"):

```
chore: initialize project structure (src/, api/, dashboard/, tests/)
docs: preserve original EDA + logistic regression notebook
refactor: extract data loading into src/data/load_data.py
refactor: extract train/test split into src/data/preprocess.py
feat: add feature engineering (Amount_log, Time_hour, Time_day)
feat: add class-imbalance strategies (class_weight, SMOTE, ADASYN)
feat: add model factory for LogReg/RandomForest/XGBoost/LightGBM/CatBoost
feat: add evaluation module with PR-AUC and cost-based threshold search
feat: add MLflow-tracked training/comparison pipeline
feat: add Optuna hyperparameter tuning for best model/strategy
feat: add SHAP global and per-prediction explainability
feat: add FastAPI service with /predict, /predict/batch, /explain
feat: add Streamlit dashboard for batch scoring and single-transaction checks
test: add unit tests for features, evaluation, and API
chore: add Dockerfile and docker-compose for API + dashboard
chore: add DVC pipeline for data/model versioning
ci: add GitHub Actions workflow (lint, test, docker build)
docs: add production README with architecture, results, deployment guide
```

Commit in roughly this order and each diff stays reviewable — much
stronger signal than one giant "final project" commit.
