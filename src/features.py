from __future__ import annotations
import numpy as np
import pandas as pd

TARGET_COL = "price_eur_mwh"
HORIZON_HOURS = 24


def build_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    horizon_hours: int = HORIZON_HOURS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Erzeugt strikt leakage-freie Features für eine Day-Ahead-Prognose (t + horizon).

    Alle Lag- und Rolling-Features basieren mindestens auf `shift(horizon_hours)`,
    sodass zum Prognosezeitpunkt keine zukünftigen oder zu nahen Werte einfließen.
    """
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values("timestamp").reset_index(drop=True)

    # Kalender-Features
    hour = data["timestamp"].dt.hour
    dow = data["timestamp"].dt.dayofweek
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    data["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    data["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    data["is_weekend"] = (dow >= 5).astype(int)

    # Exogene Prognose-Features (falls vorhanden, z. B. Residuallast / Wind-Solar)
    for col in ["load_forecast_mw", "renewable_share_fc"]:
        if col in data.columns:
            data[f"{col}_lag_24h"] = data[col].shift(horizon_hours)

    # Leakage-freie Preis-Lags (mindestens horizon_hours zurück)
    base_lag = data[target_col].shift(horizon_hours)
    for lag in [0, 1, 24, 144]:  # entspricht t-24h, t-25h, t-48h, t-168h
        col_name = f"price_lag_{horizon_hours + lag}h"
        data[col_name] = data[target_col].shift(horizon_hours + lag)

    # Rollierende Statistiken auf dem bereits um horizon_hours verschobenen Signal
    data["price_roll_mean_24h"] = base_lag.rolling(24, min_periods=24).mean()
    data["price_roll_std_24h"] = base_lag.rolling(24, min_periods=24).std()
    data["price_roll_mean_168h"] = base_lag.rolling(168, min_periods=168).mean()

    feature_cols = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "price_lag_24h",
        "price_lag_25h",
        "price_lag_48h",
        "price_lag_168h",
        "price_roll_mean_24h",
        "price_roll_std_24h",
        "price_roll_mean_168h",
    ]
    for col in ["load_forecast_mw_lag_24h", "renewable_share_fc_lag_24h"]:
        if col in data.columns:
            feature_cols.append(col)

    valid_mask = data[feature_cols + [target_col]].notna().all(axis=1)
    X = data.loc[valid_mask, feature_cols].copy()
    y = data.loc[valid_mask, target_col].copy()
    X.index = data.loc[valid_mask, "timestamp"]
    y.index = data.loc[valid_mask, "timestamp"]
    return X, y
