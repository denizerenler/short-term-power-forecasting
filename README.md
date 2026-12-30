# Short-Term Power Forecasting

Kompaktes Referenz-Repository für 24h-Strompreisprognosen (Day-Ahead-Horizont) mit zeitlich getrennter Validierung (`TimeSeriesSplit`), Leakage-Kontrolle und Baseline-Vergleich. Ergänzung zu `energy-market-analytics` (BESS-Optimierung) und `energy-kpi-sql-pipeline` (SQL & Anomalien).

*Hinweis: Alle Zeitreihen sind synthetisch generiert (keine realen Markt- oder Kundendaten). Die Reihe enthält eine klare Tages- und Wochenstruktur. Modelle mit Kalender-Features schlagen die Persistenz-Baselines deshalb leichter als unter realen Marktregimen. Ein Test mit echten Daten (z. B. SMARD) ist als nächster Schritt vorgesehen.*

## Ergebnisse (synthetische Daten)

Out-of-Fold-Prognosen über alle Testblöcke (n = 1.640 h). Bias = Ist − Prognose, ein positiver Wert bedeutet leichte Unterprognose.

| Modell | MAE | RMSE | Bias | MAE vs. Naive Lag-24h |
| :--- | ---: | ---: | ---: | ---: |
| HistGradientBoosting | 8,95 | 11,24 | +1,27 | ca. −22 % |
| Ridge | 8,90 | 11,06 | +1,02 | ca. −22 % |
| Naive Lag-24h | 11,44 | 14,27 | +0,02 | – |
| Naive Lag-168h | 11,17 | 14,05 | +0,55 | ca. −2 % |

Letzte 7 Tage (168 h): `HistGBR` MAE 9,27 / RMSE 11,39 / Bias +0,95, `Naive Lag-24h` MAE 11,47 / RMSE 14,49 / Bias +0,72.

**Einordnung:**
* Beide Modelle liegen etwa 20–22 % im MAE unter den Baselines. `HistGBR` und `Ridge` sind praktisch gleichauf. Das passt zur synthetischen Struktur, die weitgehend durch Kalender und Lags erklärbar ist. Ein Vorteil nichtlinearer Modelle ist hier nicht belegt.
* Der positive Bias von `HistGBR` deutet auf eine leichte Unterprognose hin, vermutlich durch Glättung von Spitzen.

![Forecast Overview](outputs/forecast_overview.png)

## Methodik
* **Prognosezeitpunkt & Leakage-Schutz (`src/features.py`):** Abgabe um 12:00 Uhr für den Folgetag (24h-Horizont). Lag- und Rolling-Features nutzen nur Informationen, die zum Stichtag vorliegen: `shift(24)`-Basis für Preis-Lags (24h/25h/48h/168h), rollierende 24h/168h-Statistiken, zyklische Kalender-Features und verzögerte exogene Signale (Last- und EE-Prognosen).
* **Validierung (`src/train_evaluate.py`):** `HistGradientBoostingRegressor` und `Ridge` im 5-Fold `TimeSeriesSplit` (Expanding Window, Training immer vor dem Testblock) gegen `Naive Lag-24h` und `Naive Lag-168h` (gleicher Wochentag). Der erste Trainingsblock wird nie getestet, die Out-of-Fold-Auswertung deckt daher nur die späteren Testblöcke ab.
* **Visualisierung (`src/plot_forecast.py`):** Prognose vs. Realisierung und Residuenvergleich (`HistGBR` vs. `Naive Lag-24h`) mit Kennzahlen.

## Einschränkungen
* Synthetische Daten, kurzer Zeitraum, Ergebnisse nicht auf reale Märkte übertragbar.
* Kein Wiederholungstest, keine Konfidenzintervalle. Unterschiede zwischen `HistGBR` und `Ridge` sind nicht belastbar.
* **Hyperparameter:** Fest gesetzt (kein Tuning auf Testdaten): `Ridge(alpha=10.0)` und `HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=200, random_state=42)`.

## Struktur
```text
src/features.py          Feature-Pipeline ohne Data Leakage
src/train_evaluate.py    Walk-Forward-Training, KPI-Export (outputs/metrics_summary.csv, outputs/predictions_oof.csv)
src/plot_forecast.py     Chart (outputs/forecast_overview.png)
tests/test_features.py   Tests zu Leakage-Freiheit und Determinismus.
```

## Schnellstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/train_evaluate.py
python src/plot_forecast.py
python -m pytest -q
```
