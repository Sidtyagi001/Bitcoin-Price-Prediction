# Usage Guide

Everything the platform can do, from a first install to recording and resolving forecasts.
For *why* the system is built this way see [PROJECT_GUIDE.md](PROJECT_GUIDE.md); for measured results see the [README](../README.md) and [AUDIT.md](AUDIT.md).

- [1. First run](#1-first-run)
- [2. Train the models](#2-train-the-models)
- [3. Run the walk-forward backtest](#3-run-the-walk-forward-backtest)
- [4. Launch the dashboard](#4-launch-the-dashboard)
- [5. A tour of the seven sections](#5-a-tour-of-the-seven-sections)
- [6. Generate, record and resolve forecasts](#6-generate-record-and-resolve-forecasts)
- [7. Data: providers, caching and refresh](#7-data-providers-caching-and-refresh)
- [8. Configuration and environment variables](#8-configuration-and-environment-variables)
- [9. Command-line reference](#9-command-line-reference)
- [10. Using the library from Python](#10-using-the-library-from-python)
- [11. Artifacts and files on disk](#11-artifacts-and-files-on-disk)
- [12. Tests and screenshots](#12-tests-and-screenshots)
- [13. Troubleshooting](#13-troubleshooting)

---

## 1. First run

Requirements: Python 3.11 (tested; 3.10+ expected to work), ~2 GB free disk for the virtual environment and PyTorch (CPU build), no GPU and no API keys.

```bash
git clone https://github.com/Sidtyagi001/Bitcoin-Price-Prediction.git
cd Bitcoin-Price-Prediction

python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` starts with `--extra-index-url https://download.pytorch.org/whl/cpu`, so the CPU-only PyTorch wheel is installed on every platform. If you already have a CUDA-enabled PyTorch you want to keep, install PyTorch first and then `pip install -r requirements.txt`.

Then train once, backtest, and start the app:

```bash
python -m forecasting.train --refresh-data
python -m evaluation.run_backtests
python -m streamlit run app.py
```

Open the URL Streamlit prints (normally <http://localhost:8501>). The sidebar footer shows the data source, last daily bar, model run id and ledger-chain status.

> **No training yet?** Every dashboard section handles a missing manifest gracefully and tells you which command to run. Training is the only mandatory step.

Optional: `cp .env.example .env` (Windows: `copy .env.example .env`) and edit. Every variable has a working default; see [section 8](#8-configuration-and-environment-variables).

## 2. Train the models

```bash
python -m forecasting.train                 # uses cached/fetched daily history
python -m forecasting.train --refresh-data  # force a fresh download first
python -m forecasting.train --horizons 1 7 30 --models all
```

What one run does:

1. Loads validated daily BTC/USD bars from the market engine (Binance primary; failover chain — see section 7).
2. Builds the causal feature matrix (returns lags, moving averages, RSI, MACD, Bollinger %B/width, ATR, realised volatility, momentum, volume ratios and more — 30 features on full history).
3. Splits chronologically **70 / 15 / 15 %** into train, validation and test (never shuffled). The test split is touched exactly once, for the final reported score.
4. Fits every model for every horizon. Labels are *forward log returns* over the horizon; the predicted price is reconstructed from the origin close.
5. Saves one artifact per model × horizon under `artifacts/models/<run_id>/`, plus:
   - `artifacts/models/latest.json` — the manifest the dashboard reads (config, data provenance, splits, metrics, latest forecast per artifact),
   - `artifacts/models/<run_id>.json` — the same manifest archived under the run id,
   - `artifacts/reports/metrics_summary.csv` — flat table of every metric.

Each manifest record also stores its split ranges (first origin → last target date for train, validation and test), training row counts, fit time and the latest forecast.

A full run took **about 7 minutes on CPU** in the reference run (started 14:20, finished 14:27 local time; `20261226-085004`, 8 models × 3 horizons = 24 artifacts). Logs go to stdout and are captured for the reference runs in `artifacts/logs/`.

Useful variations:

| Goal | Command |
|------|---------|
| Quick smoke of one model/horizon | `python -m forecasting.train --models linear_regression --horizons 1` |
| Retrain after changing `config/models.yaml` | `python -m forecasting.train --refresh-data` |
| Inspect the CLI | `python -m forecasting.train --help` |

After a new run, press **Clear dashboard caches** in the Data Center (or restart Streamlit) so views pick up the new manifest.

## 3. Run the walk-forward backtest

The backtest is the honest test of skill: every prediction is made with only the data available at that origin, models are periodically refit, and three naive baselines are scored alongside.

```bash
python -m evaluation.run_backtests                          # 8 models + 3 baselines, horizons 1/7/30
python -m evaluation.run_backtests --horizons 1             # one horizon
python -m evaluation.run_backtests --horizons 1 --baselines-only
python -m evaluation.run_backtests --horizons 7 --models linear_regression random_forest
python -m evaluation.run_backtests --refresh-data           # refresh daily data first
```

Defaults (in `config/models.yaml` → `backtest`):

| Setting | Default | Meaning |
|---------|---------|---------|
| `initial_train_fraction` | 0.55 | first 55 % of history is the initial training window |
| `refit_every` | 30 | tabular models refit every 30 bars |
| `deep_refit_every` | 180 | LSTM / GRU / N-BEATS refit every 180 bars (CPU-friendly) |
| `deep_epochs` | 25 | epochs per deep refit |

**Runtime warning:** the full run is expensive on CPU — in the reference run it took well over an hour because the neural models retrain dozens of times per horizon. Start with `--baselines-only` or a single horizon/model while exploring.

Outputs in `artifacts/reports/`:

- `backtest_summary.json` — config, data provenance, timestamp and one result per series × horizon,
- `backtest_comparison.csv` — flat table (`horizon, model, label, is_baseline, n_predictions, n_refits, rmse, mae, mape, r2, directional_accuracy, duration_s`),
- `backtest_predictions_h1.csv`, `backtest_predictions_h7.csv`, `backtest_predictions_h30.csv` — per-origin predictions drawn by the Backtesting Laboratory.

The Backtesting Laboratory reads these files; run only one horizon and the other tabs say "no report for this horizon yet".

## 4. Launch the dashboard

```bash
python -m streamlit run app.py
# optional flags
python -m streamlit run app.py --server.port 8502 --server.headless true
```

The app is a single Streamlit process (local, no login). All charts are Plotly, rendered dark-themed. Navigation is the radio list at the top of the sidebar.

## 5. A tour of the seven sections

| # | Section | What it answers | Controls you will use |
|---|---------|-----------------|-----------------------|
| 01 | **Market Overview** | Where is BTC right now, what regime is it in, and what do the models say for the newest run? | Price-range chips (`90D / 180D / 365D / All`), vol/momentum gauge, latest forecast cards |
| 02 | **Market Analysis** | What do the candles and indicators say? | Timeframe selector, overlay toggles (SMA/EMA/Bollinger), sub-chart indicators, **Refresh data**, tabs *Candlestick Studio* / *Technical Dashboard* |
| 03 | **AI Prediction Center** | What is model X's forecast for +1/+7/+30 days, with what uncertainty? | Model select, horizon multi-select, **Refresh data**, **Generate & record in ledger**, forecast chart + metadata + model track record + prediction history |
| 04 | **AI Model Laboratory** | How do the 8 models compare on held-out data, and why? | Horizon chips (+1d/+7d/+30d), metric select (RMSE / MAE / MAPE / R² / directional accuracy), leaderboard, model inspector, scorecard across horizons, feature set, run history |
| 05 | **Backtesting Laboratory** | Does the model beat naive baselines over ~1,500 rolling origins? | Horizon + metric chips, baseline toggle, sort, prediction drill-down, **Download predictions CSV (this horizon)** |
| 06 | **Data Center** | Where does every number come from and what is cached? | **Refresh daily history now**, **Clear dashboard caches**, per-interval **Download OHLCV CSV**, cache metadata, validation report, processed data preview, legacy dataset summary, artifact inventory |
| 07 | **Prediction vs Reality** | Were recorded forecasts right? | **Resolve pending forecasts**, **Re-verify hash chain**, status/ model / horizon filters, **Export filtered ledger (CSV)** |

Every chart is interactive (Plotly toolbar: zoom, pan, autoscale, camera). Chart images are not stored by the app.

## 6. Generate, record and resolve forecasts

This is the accountability loop that separates the platform from a notebook demo.

1. Open **AI Prediction Center**, pick a model and one or more horizons. Forecast cards show the predicted price, expected % change and an empirical 80 % interval. The interval comes from the model's own held-out residuals — it is not a guarantee.
2. Press **Generate & record in ledger**. The forecast is written to `artifacts/ledger/predictions.db` (SQLite) with origin date/close, target date, horizon, model, predicted price, interval bounds and model version (run id). The write is idempotent: pressing the button again for the same model/horizon/origin/version does not duplicate the record.
3. Open **Prediction vs Reality**. Each record is *pending* until the daily close of its target date exists in validated data. Because targets are in the future, **a fresh ledger legitimately contains only pending records** (the reference ledger holds 24 pending records: 8 models × 3 horizons, from the 2026-12-25 close).
4. After the target dates pass and new data is fetched, press **Resolve pending forecasts**. Resolution is the only update the ledger allows: it fills `actual_price`, `actual_date`, `resolved_at`, `abs_error`, `pct_error` and `directional_correct` from the validated close on the target date (the forecast fields and hashes are never touched). It only runs *after* the fact — if the exact target-day bar is missing, the first available bar after the target date is used and recorded as `actual_date`; if no bar exists yet the record stays pending and is reported as "waiting for data".
5. Press **Re-verify hash chain** at any time. Each record stores the previous record's hash; `record_hash = SHA-256(prev_hash + canonical forecast fields)`, chained from a fixed genesis hash over every immutable forecast field (model, horizon, origin, target, predicted price, interval, version …). Any edit or deletion of those fields breaks verification at the tampered row; the sidebar footer also shows *intact / broken*.
6. Use the filters (status, model, horizon) and **Export filtered ledger (CSV)** to download exactly what is shown.

Notes:

- Records are *never deleted or rewritten* by the app. The ledger is the audit trail — treat `artifacts/ledger/predictions.db` as append-only data and back it up if you experiment.
- Resolved-sample metrics (MAE, MAPE, directional accuracy) are shown only over resolved records; with a handful of resolved rows they are statistically noisy.
- Recording is per model; to record every model, switch the model and press the button again.

## 7. Data: providers, caching and refresh

- **No API key needed.** Daily and intraday OHLCV come from public endpoints. Default failover order: `binance → kraken → coinbase → coingecko` (configurable with `MARKET_PROVIDERS`).
- **Binance BTC/USDT is used as a BTC/USD proxy** and labelled `BTC/USD` (crypto–dollar) in the UI. The quote asset difference is a known, documented approximation. Binance data starts 2017-08-17, which is why the reference history starts there.
- **Provider fallbacks:** Kraken and Coinbase supply OHLC bars; CoinGecko is a close-only fallback (`has_ohlc = False`). When OHLC is unavailable the feature builder automatically drops high/low-based indicators (ATR, Bollinger, etc.) instead of inventing values; the manifest records `has_ohlc`.
- **Validation** (`market/engine.py`): timestamps normalised to UTC, rows sorted and de-duplicated, rows with missing or non-positive OHLC, `high < low`, or inconsistent high/low dropped, incomplete in-progress bars dropped, gaps detected and counted (`missing_bars`) and reported — **never forward-filled with invented bars**.
- **Caching:** validated history is cached in `artifacts/cache/ohlcv_BTCUSD_1d.csv` with a JSON sidecar (`ohlcv_BTCUSD_1d.json`) recording provider, fetch time, rows, last bar and validation report. Daily cache TTL defaults to 360 minutes, intraday to 15. If the network is down after the TTL, the stale cache is served and **clearly labelled `stale`** in the UI and manifest. If no cache exists and all providers fail, a `MarketDataUnavailable` error is raised — the app never fabricates data.
- **Spot ticker:** `artifacts/cache/spot_BTCUSD.json` holds the latest price/24h change for the overview header (cached briefly).
- **Refresh:** *Refresh data* (Market Analysis, Prediction Center), *Refresh daily history now* (Data Center, primary button) forces a fetch and revalidation. *Clear dashboard caches* only clears Streamlit's in-memory data caches so files changed by CLI runs are re-read.

## 8. Configuration and environment variables

`.env.example` documents every variable; all are optional.

| Variable | Default | Purpose |
|----------|---------|---------|
| `BTC_SYMBOL` | `BTC/USD` | Label/quote used throughout the UI and cache names |
| `MARKET_PROVIDERS` | `binance,kraken,coinbase,coingecko` | Ordered failover list |
| `MARKET_HTTP_TIMEOUT` | `15` | Seconds per HTTP request |
| `CACHE_TTL_INTRADAY_MINUTES` | `15` | Freshness window for intraday caches |
| `CACHE_TTL_DAILY_MINUTES` | `360` | Freshness window for daily cache |
| `COINGECKO_API_KEY` | *(empty)* | Optional CoinGecko demo key; only raises rate limits |
| `RANDOM_SEED` | `42` | Seed for reproducible training |
| `ARTIFACTS_DIR` | `artifacts` | Root for cache/models/ledger/reports/logs (absolute or relative to the repo) |
| `RAW_DATA_PATH` | `data/raw/bitcoin_dataset.csv` | Legacy dataset used for the Data Center audit panel |
| `MODEL_CONFIG_PATH` | `config/models.yaml` | Alternative model/split/backtest config |

Model hyperparameters, split fractions, horizons, feature windows and backtest schedules live in [`config/models.yaml`](../config/models.yaml). Thresholds such as validation warnings are in `config/settings.py`.

## 9. Command-line reference

| Command | What it does |
|---------|--------------|
| `python -m forecasting.train [--refresh-data] [--horizons ...] [--models ...]` | Train, evaluate on the chronological test split, write artifacts + manifest + `metrics_summary.csv` |
| `python -m evaluation.run_backtests [--refresh-data] [--horizons ...] [--models ...] [--baselines-only]` | Walk-forward backtest with naive/drift/linear-trend baselines |
| `python -m streamlit run app.py` | Start the dashboard |
| `python -m pytest -q` | Run the 130-test suite (no network, synthetic data, isolated temp artifacts) |
| `python scripts/capture_screenshots.py --url http://localhost:8501 --out docs/images` | Re-capture documentation screenshots with Playwright (Edge/Chromium) |

## 10. Using the library from Python

```python
from market.engine import MarketDataEngine
from forecasting.predictor import forecast_many
from forecasting import tracker

engine = MarketDataEngine()
md = engine.get_history("1d")                      # validated, cached daily bars

forecasts = forecast_many("xgboost", [1, 7, 30], market_data=md)
for f in forecasts:
    print(f.horizon, round(f.predicted_price, 2), f.interval_low, f.interval_high)

# append to the ledger (idempotent) and resolve whatever is now knowable
for f in forecasts:
    tracker.record_forecast(f)
print(tracker.resolve_predictions(md.frame))   # scores any pending record whose target close is now known
print(tracker.verify_chain())                   # (ok, [ids of broken rows])
print(tracker.summary())
```

Lower-level pieces are equally importable: `features.builder.build_features`, `preprocessing.pipeline.chronological_split`, `models.registry.create_model`, `evaluation.metrics.regression_metrics`, `evaluation.backtest.WalkForwardBacktester`.

## 11. Artifacts and files on disk

```
artifacts/
├── cache/      ohlcv_BTCUSD_{1d,1h,...}.csv + .json sidecars, spot_BTCUSD.json
├── models/     <run_id>/<model>_h<horizon>.<ext>, <run_id>.json, latest.json
├── ledger/     predictions.db  (append-only, hash-chained SQLite)
├── reports/    metrics_summary.csv, backtest_summary.json, backtest_comparison.csv,
│               backtest_predictions_h{1,7,30}.csv
└── logs/       training / backtest logs
```

Everything under `artifacts/` is runtime data: it is gitignored, safe to delete, and regenerated by the CLI commands. `data/raw/bitcoin_dataset.csv` and `notebooks/legacy/…ipynb` are preserved originals and are **not** used for training (see [AUDIT.md](AUDIT.md)).

## 12. Tests and screenshots

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium      # only for screenshot capture
python -m pytest -q                        # 130 tests, ~1–2 min

# with the dashboard running on :8501
python scripts/capture_screenshots.py --url http://localhost:8501 --out docs/images
```

The test suite never touches the network or your real `artifacts/`: fixtures write a small synthetic OHLCV series to a temp artifacts directory and train tiny models. Coverage includes metric edge cases (zero-actual MAPE safeguard), indicator causality (no look-ahead), feature alignment, provider failover/cache/stale/missing behaviour, model save-load round-trips, training manifest completeness, ledger append/dedupe/tamper/resolution, and backtest embargo invariants.

## 13. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| "This section failed to render" / "No trained artifacts" | Run `python -m forecasting.train --refresh-data`; then **Clear dashboard caches** in Data Center |
| "Data status: stale" pill | Network unavailable when cache TTL expired; the stale cache is served and labelled. Reconnect and press **Refresh data** |
| `MarketDataUnavailable` | No cache and all providers failed (offline/firewall/rate-limit). Check connectivity or `MARKET_PROVIDERS`; the app will not invent bars |
| `has_ohlc = False` / fewer features | Only a close-only provider (CoinGecko) was reachable; OHLC indicators are dropped automatically |
| Backtest tab says "No backtest report found" | Run `python -m evaluation.run_backtests` (or the horizon is missing from the last run) |
| Backtest runs for hours on CPU | Expected for all 8 models × 3 horizons; use `--horizons 1 --models ...` or `--baselines-only`. Deep models retrain ~9 times per horizon by design |
| Ledger shows only "Pending" | Normal right after recording: target dates are in the future. Resolve after the target daily close is available |
| Tracker "Hash chain broken at #n" | The database was edited outside the app. Restore from backup; the ledger is designed to make tampering visible |
| `pip install torch` downloads gigabytes | Ensure `requirements.txt` is used unchanged so the `--extra-index-url` CPU wheel is selected; or pre-install CPU torch |
| Playwright screenshot fails | The script tries system Microsoft Edge, then Chrome, then Playwright's bundled Chromium; if none is installed run `python -m playwright install chromium`. The dashboard must be reachable at `--url` (default `http://localhost:8501`) |
| Stale numbers after a CLI run | Streamlit caches are TTL-based; use **Clear dashboard caches** or restart the server |
