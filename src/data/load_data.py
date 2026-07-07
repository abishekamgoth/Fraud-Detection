"""
Data loading utilities.

Your original notebook did `pd.read_csv('creditcard.csv')` directly.
That's fine for exploration, but a production pipeline needs a single,
testable function that:
  1. Fails loudly with a helpful message if the dataset is missing.
  2. Validates the schema so a corrupted/incompatible CSV is caught early.
  3. Can be reused identically by training, the API, and tests.
"""

import logging
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH, TARGET_COL

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = (
    ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Kaggle credit-card-fraud CSV.

    Parameters
    ----------
    path : Path
        Location of ``creditcard.csv``. Defaults to ``data/raw/creditcard.csv``.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If the dataset hasn't been downloaded/placed yet.
    ValueError
        If the CSV doesn't match the expected schema.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download it from Kaggle "
            "(https://www.kaggle.com/mlg-ulb/creditcardfraud) and place "
            "'creditcard.csv' in 'data/raw/', or run "
            "'dvc pull' if it is already tracked with DVC."
        )

    df = pd.read_csv(path)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    logger.info("Loaded raw data: %s rows, %s columns", *df.shape)
    logger.info(
        "Class balance -> genuine: %s, fraud: %s (%.4f%% fraud)",
        (df[TARGET_COL] == 0).sum(),
        (df[TARGET_COL] == 1).sum(),
        100 * df[TARGET_COL].mean(),
    )
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    load_raw_data()
