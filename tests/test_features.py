import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features.build_features import add_amount_features, add_time_features, engineer_features
from src.features.imbalance import get_class_weight, get_scale_pos_weight


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "Time": [0, 3600, 90000],
            "Amount": [10.0, 0.0, 500.0],
            "Class": [0, 1, 0],
        }
    )


def test_add_time_features_creates_hour_and_day(sample_df):
    out = add_time_features(sample_df)
    assert "Time_hour" in out.columns
    assert "Time_day" in out.columns
    assert out.loc[0, "Time_hour"] == 0
    assert out.loc[1, "Time_hour"] == 1


def test_add_amount_features_is_non_negative(sample_df):
    out = add_amount_features(sample_df)
    assert (out["Amount_log"] >= 0).all()


def test_engineer_features_preserves_row_count(sample_df):
    out = engineer_features(sample_df)
    assert len(out) == len(sample_df)


def test_class_weight_inversely_proportional():
    y = pd.Series([0] * 90 + [1] * 10)
    weights = get_class_weight(y)
    assert weights[1] > weights[0]


def test_scale_pos_weight_matches_ratio():
    y = pd.Series([0] * 80 + [1] * 20)
    assert get_scale_pos_weight(y) == pytest.approx(4.0)
