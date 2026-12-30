import numpy as np
import pandas as pd
from src.features import HORIZON_HOURS, TARGET_COL, build_features


def _sample_df(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ts = pd.date_range("2026-10-01", periods=n, freq="h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            TARGET_COL: 70.0 + rng.normal(0, 5, n),
            "load_forecast_mw": 50000.0 + rng.normal(0, 500, n),
            "renewable_share_fc": 0.4,
        }
    )


def test_no_future_leakage_in_features() -> None:
    df = _sample_df()
    X, y = build_features(df, horizon_hours=HORIZON_HOURS)
    assert TARGET_COL not in X.columns
    assert X.index.equals(y.index)
    assert not X.isna().any().any()


def test_deterministic_feature_generation() -> None:
    df = _sample_df()
    X1, y1 = build_features(df)
    X2, y2 = build_features(df)
    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)
