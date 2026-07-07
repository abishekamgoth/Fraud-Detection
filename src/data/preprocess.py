"""
Train/test splitting and persistence.

Same stratified split idea you used originally (`stratify=y`), but now
it's a reusable function, and we persist the split to
`data/processed/` so every experiment (different models, different
imbalance strategies) trains and evaluates on the EXACT same rows -
essential for a fair comparison and for MLflow run reproducibility.
"""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DATA_DIR, RANDOM_STATE, TARGET_COL, TEST_SIZE, TEST_PATH, TRAIN_PATH
from src.data.load_data import load_raw_data

logger = logging.getLogger(__name__)


def split_data(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COL],
    )
    logger.info("Train shape: %s | Test shape: %s", train_df.shape, test_df.shape)
    return train_df, test_df


def save_splits(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)
    logger.info("Saved processed splits to %s", PROCESSED_DATA_DIR)


def load_splits():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, test_df


def run_split_pipeline():
    df = load_raw_data()
    train_df, test_df = split_data(df)
    save_splits(train_df, test_df)
    return train_df, test_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_split_pipeline()
