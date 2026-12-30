from __future__ import annotations
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PREDS_PATH = BASE_DIR / "outputs" / "predictions_oof.csv"
RAW_PATH = BASE_DIR / "data" / "hourly_market_sample.csv"
OUT_PATH = BASE_DIR / "outputs" / "forecast_overview.png"


def metrics(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    return mae, rmse, bias


def main() -> None:
    df = pd.read_csv(PREDS_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    raw = pd.read_csv(RAW_PATH)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    lag168_map = raw.set_index("timestamp")["price_eur_mwh"].shift(168)

    best = df[df["model"] == "HistGBR"].sort_values("timestamp").copy()
    best["naive_168h"] = best["timestamp"].map(lag168_map)
    best = best.dropna(subset=["naive_168h"])

    # Kennzahlen über den gesamten 5-Fold TimeSeriesSplit OOF-Zeitraum
    y_all = best["actual"].to_numpy()
    p_hist_all = best["prediction"].to_numpy()
    p_24_all = best["naive_24h"].to_numpy()
    p_168_all = best["naive_168h"].to_numpy()

    m_hist_all = metrics(y_all, p_hist_all)
    m_24_all = metrics(y_all, p_24_all)
    m_168_all = metrics(y_all, p_168_all)

    # Letzte 7 Tage (168h) für Detailansicht + Fenster-Kennzahlen
    window = best.tail(7 * 24).copy()
    idx = window["timestamp"]
    y_w = window["actual"].to_numpy()
    p_hist_w = window["prediction"].to_numpy()
    p_24_w = window["naive_24h"].to_numpy()
    p_168_w = window["naive_168h"].to_numpy()

    m_hist_w = metrics(y_w, p_hist_w)
    m_24_w = metrics(y_w, p_24_w)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.7, 1.25]}
    )

    ax_top.plot(idx, y_w, color="#1f77b4", lw=1.9, label="Realisiert (EUR/MWh)")
    ax_top.plot(
        idx,
        p_hist_w,
        color="#ff7f0e",
        lw=1.55,
        label=(
            f"HistGBR OOF (alle Folds): MAE {m_hist_all[0]:.1f}, RMSE {m_hist_all[1]:.1f}, "
            f"Bias {m_hist_all[2]:+.1f} | 7d MAE {m_hist_w[0]:.1f}"
        ),
    )
    ax_top.plot(
        idx,
        p_24_w,
        color="#2ca02c",
        lw=1.25,
        ls="--",
        alpha=0.85,
        label=(
            f"Naive Lag-24h (alle Folds): MAE {m_24_all[0]:.1f}, RMSE {m_24_all[1]:.1f}, "
            f"Bias {m_24_all[2]:+.1f} | 7d MAE {m_24_w[0]:.1f}"
        ),
    )
    ax_top.plot(
        idx,
        p_168_w,
        color="#7f7f7f",
        lw=1.2,
        ls=":",
        alpha=0.85,
        label=f"Naive Lag-168h (alle Folds): MAE {m_168_all[0]:.1f}, RMSE {m_168_all[1]:.1f}, Bias {m_168_all[2]:+.1f}",
    )

    ax_top.set_title(
        "Day-Ahead-Preisprognose (synthetisch, Abgabe 12:00 für Folgetag, 5-Fold TimeSeriesSplit OOF, 7d-Ausschnitt)"
    )
    ax_top.set_ylabel("Preis (EUR/MWh)")
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=1,
        fontsize=8.8,
        frameon=True,
    )

    # Ruhiger Residuenvergleich: nur HistGBR vs. Naive Lag-24h
    ax_bot.plot(idx, y_w - p_hist_w, color="#ff7f0e", lw=1.35, label="Fehler HistGBR (Ist - Prognose)")
    ax_bot.plot(idx, y_w - p_24_w, color="#2ca02c", lw=1.1, ls="--", alpha=0.8, label="Fehler Naive Lag-24h")
    ax_bot.axhline(0.0, color="black", lw=0.8)
    ax_bot.set_ylabel("Fehler (EUR/MWh)")
    ax_bot.set_xlabel("Datum")
    ax_bot.grid(True, alpha=0.3)
    ax_bot.legend(loc="upper right", ncol=2, fontsize=8.5)

    ax_bot.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))

    fig.tight_layout(h_pad=2.4)
    fig.savefig(OUT_PATH, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Grafik gespeichert: {OUT_PATH}")


if __name__ == "__main__":
    main()
