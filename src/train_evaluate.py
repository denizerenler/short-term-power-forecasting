from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

try:
    from src.features import HORIZON_HOURS, TARGET_COL, build_features
except ModuleNotFoundError:
    from features import HORIZON_HOURS, TARGET_COL, build_features

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "hourly_market_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def generate_synthetic_market_data(path: Path) -> pd.DataFrame:
    """Erzeugt eine deterministische 90-Tage-Stundenreihe (Strompreis + Last/EE-Signale)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = 90 * 24
    ts = pd.date_range("2026-09-01 00:00:00", periods=n, freq="h")
    hour = ts.hour.to_numpy()
    dow = ts.dayofweek.to_numpy()

    weekend_factor = np.where(dow >= 5, -10.0, 0.0)
    daily_curve = 22.0 * np.sin(2 * np.pi * (hour - 8) / 24.0) + 10.0 * np.sin(
        4 * np.pi * (hour - 18) / 24.0
    )
    renewable_share = np.clip(0.38 + 0.14 * np.sin(2 * np.pi * (hour - 12) / 24.0) + rng.normal(0, 0.05, n), 0.05, 0.85)
    load_fc = 52000 + 8500 * np.sin(2 * np.pi * (hour - 9) / 24.0) + weekend_factor * 400 + rng.normal(0, 1200, n)

    ar_noise = np.zeros(n)
    eps = rng.normal(0, 7.5, n)
    for t in range(1, n):
        ar_noise[t] = 0.65 * ar_noise[t - 1] + eps[t]

    price = np.clip(
        82.0 + daily_curve + weekend_factor - 35.0 * (renewable_share - 0.38) + ar_noise,
        -15.0,
        260.0,
    )

    df = pd.DataFrame(
        {
            "timestamp": ts,
            TARGET_COL: np.round(price, 2),
            "load_forecast_mw": np.round(load_fc, 1),
            "renewable_share_fc": np.round(renewable_share, 3),
        }
    )
    df.to_csv(path, index=False)
    return df


def evaluate_models(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-Forward-Evaluation (TimeSeriesSplit) gegen Naive-Persistence-Baseline."""
    tscv = TimeSeriesSplit(n_splits=5)
    oof_records = []

    models = {
        "Ridge": lambda: Ridge(alpha=10.0),
        "HistGBR": lambda: HistGradientBoostingRegressor(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=42
        ),
    }

    baseline_preds, baseline_actuals = [], []
    model_preds = {name: [] for name in models}
    model_actuals = {name: [] for name in models}

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

        # Naive Day-Ahead-Baseline: Preis vor 24h
        naive_pred = X_test["price_lag_24h"].to_numpy()
        baseline_preds.extend(naive_pred)
        baseline_actuals.extend(y_test.to_numpy())

        for name, factory in models.items():
            model = factory()
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            model_preds[name].extend(pred)
            model_actuals[name].extend(y_test.to_numpy())

            for ts, actual, p in zip(X_test.index, y_test.to_numpy(), pred):
                oof_records.append(
                    {
                        "timestamp": ts,
                        "fold": fold,
                        "model": name,
                        "actual": actual,
                        "prediction": p,
                        "naive_24h": X_test.loc[ts, "price_lag_24h"],
                    }
                )

    base_mae = mean_absolute_error(baseline_actuals, baseline_preds)
    base_rmse = root_mean_squared_error(baseline_actuals, baseline_preds)

    rows = [
        {
            "model": "Naive_Lag_24h",
            "mae_eur_mwh": round(base_mae, 2),
            "rmse_eur_mwh": round(base_rmse, 2),
            "rmse_skill_vs_naive": 0.0,
        }
    ]

    for name in models:
        mae = mean_absolute_error(model_actuals[name], model_preds[name])
        rmse = root_mean_squared_error(model_actuals[name], model_preds[name])
        skill = 1.0 - (rmse / base_rmse) if base_rmse > 0 else 0.0
        rows.append(
            {
                "model": name,
                "mae_eur_mwh": round(mae, 2),
                "rmse_eur_mwh": round(rmse, 2),
                "rmse_skill_vs_naive": round(skill, 3),
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values("rmse_eur_mwh").reset_index(drop=True)
    preds_df = pd.DataFrame(oof_records)
    return metrics_df, preds_df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else generate_synthetic_market_data(DATA_PATH)
    X, y = build_features(df, horizon_hours=HORIZON_HOURS)
    metrics_df, preds_df = evaluate_models(X, y)

    metrics_df.to_csv(OUTPUT_DIR / "metrics_summary.csv", index=False)
    preds_df.to_csv(OUTPUT_DIR / "predictions_oof.csv", index=False)

    print("Forecast-Evaluation abgeschlossen.")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
