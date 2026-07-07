"""
Generates a small SYNTHETIC dataset with the same schema as the Kaggle
'creditcard.csv' (Time, V1-V28, Amount, Class), so tests, CI, and a
first `docker compose up` smoke-test can run without needing to
download the real 150MB file first.

This is NOT a substitute for the real dataset - swap in the real
Kaggle CSV at data/raw/creditcard.csv (see README) before training the
model you'll actually report metrics for.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import RAW_DATA_PATH, RANDOM_STATE


def generate_sample(n_rows: int = 5000, fraud_rate: float = 0.0017, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(n_rows * fraud_rate))
    n_genuine = n_rows - n_fraud

    def make_block(n, fraud: bool):
        data = {"Time": rng.uniform(0, 172792, n)}
        for i in range(1, 29):
            shift = 1.5 if fraud else 0.0  # give fraud rows a mild distributional shift
            data[f"V{i}"] = rng.normal(loc=shift * ((-1) ** i), scale=1.0, size=n)
        data["Amount"] = np.abs(rng.normal(loc=150 if fraud else 88, scale=100, size=n))
        data["Class"] = 1 if fraud else 0
        return pd.DataFrame(data)

    df = pd.concat([make_block(n_genuine, False), make_block(n_fraud, True)], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample()
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Synthetic sample dataset written to {RAW_DATA_PATH} ({len(df)} rows)")
