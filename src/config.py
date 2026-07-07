"""
Central configuration for the Fraud Detection project.

Keeping every path, constant, and hyperparameter default in one place
makes the pipeline reproducible and avoids "magic strings" scattered
across notebooks/scripts (one of the biggest differences between a
learning project and a production one).
"""

from pathlib import Path

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "creditcard.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"

MODELS_DIR = ROOT_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
THRESHOLD_PATH = MODELS_DIR / "decision_threshold.json"

MLRUNS_DIR = ROOT_DIR / "mlruns"
MLFLOW_EXPERIMENT_NAME = "credit-card-fraud-detection"

# ---------------------------------------------------------------------
# Data / modeling constants
# ---------------------------------------------------------------------
TARGET_COL = "Class"
AMOUNT_COL = "Amount"
TIME_COL = "Time"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Business-driven cost assumptions used for threshold optimisation.
# Tune these to reflect your own bank/business's real numbers.
COST_FALSE_NEGATIVE = 500.0  # average loss when fraud is missed
COST_FALSE_POSITIVE = 5.0    # average cost of investigating a false alarm

# Candidate models compared in the experiment
MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]

# Imbalance-handling strategies compared for every model
IMBALANCE_STRATEGIES = ["class_weight", "smote", "adasyn"]
