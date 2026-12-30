# Short-Term Power Forecasting

Kompaktes Referenz-Repository für **24h-Strompreisprognosen** (Day-Ahead-Horizont) mit striktem **Walk-Forward-Backtesting** (`TimeSeriesSplit`), Leakage-Kontrolle und Baseline-Vergleich – als Ergänzung zu `energy-market-analytics` (BESS-Optimierung) und `energy-kpi-sql-pipeline` (SQL & Anomalien).

*Hinweis: Alle Zeitreihen in `data/hourly_market_sample.csv` sind synthetisch generiert (keine realen Markt- oder Kundendaten). Da die synthetische Reihe eine klare Tages- und Wochenstruktur enthält, schlagen Modelle mit Kalender-Features die Persistenz-Baselines leichter als unter realen Marktregimen – ein Validierungslauf mit echten Daten (z. B. SMARD) ist als nächster Test vorgesehen.*

## Überblick & Methodik
- **Prognosezeitpunkt & Leakage-Schutz (`src/features.py`):** Day-Ahead-Logik mit Abgabe um **12:00 Uhr für den Folgetag** (24h-Horizont). Alle Lag- und Rolling-Features nutzen ausschließlich Informationen bis zum Stichtag (`shift(24)`-Basis für Preis-Lags 24h/25h/48h/168h, rollierende 24h/168h-Statistiken, zyklische Kalender-Features sowie verzögerte exogene Signale wie Last- und EE-Prognosen).
- **Modell & zeitlich getrennte Validierung (`src/train_evaluate.py`):** `HistGradientBoostingRegressor` und `Ridge` im **5-Fold `TimeSeriesSplit`** (Out-of-Fold ohne Zukunftsinformation) gegen **Naive Lag-24h** und **Naive Lag-168h** (gleicher Wochentag).
- **Ergebnisse & Bias (synthetische Daten):**
  - **Alle OOF-Folds (n = 1.640 h):** `HistGBR` erreicht **MAE 8,95 / RMSE 11,24 / Bias +1,27 EUR/MWh**, `Ridge` **MAE 8,90 / RMSE 11,06 / Bias +1,02 EUR/MWh** vs. `Naive Lag-24h` (**MAE 11,44 / RMSE 14,27 / Bias +0,02**) und `Naive Lag-168h` (**MAE 11,17 / RMSE 14,05 / Bias +0,55**).
  - **Letzte 7 Tage (168 h):** `HistGBR` **MAE 9,27 / RMSE 11,39 / Bias +0,95** vs. `Naive Lag-24h` **MAE 11,47 / RMSE 14,49 / Bias +0,72**.
  - **Bias-Einordnung:** Der leichte positive Bias (`+1,27 EUR/MWh` bei `HistGBR`) zeigt eine geringe Unterprognose (Spitzenglättung), während beide Baselines näher an `0` liegen.
- **Visualisierung (`src/plot_forecast.py`):** Out-of-Fold-Prognose vs. Realisierung sowie Residuenvergleich (`HistGBR` vs. `Naive Lag-24h`) inkl. Kennzahlen (`outputs/forecast_overview.png`).

![Forecast Overview](outputs/forecast_overview.png)

## Struktur
- `src/features.py`: Feature-Pipeline ohne Data Leakage.
- `src/train_evaluate.py`: Datengenerierung, Walk-Forward-Training & KPI-Export (`outputs/metrics_summary.csv`, `outputs/predictions_oof.csv`).
- `src/plot_forecast.py`: Chart-Erstellung (`outputs/forecast_overview.png`).
- `tests/test_features.py`: Unit-Tests für Leakage-Freiheit und Determinismus.

## Schnellstart
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/train_evaluate.py
python src/plot_forecast.py
python -m pytest -q
```
