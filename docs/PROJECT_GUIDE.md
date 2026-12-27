# Project Guide — Architecture and Design

This guide explains **how the platform is built and why**, module by module. For step-by-step usage see [USAGE.md](USAGE.md); for measured results and audit evidence see [AUDIT.md](AUDIT.md) and the [README](../README.md).

## 1. Design principles

1. **No fabrication, anywhere.** Missing market bars are reported, never interpolated. A failed provider triggers failover and then a labelled stale cache, or an explicit error. An unresolved forecast stays unresolved until its outcome is known. Screenshots, metrics and docs come from real runs.
2. **No leakage by construction.** Features are trailing-window only; splits are chronological; preprocessing statistics are learned inside the training fold; the test split is scored once; the backtest embargoes every training target that lands after the forecast origin.
3. **Baselines are first-class.** A model score means nothing without "predict no change" on the same origins. Naive, drift and log-trend baselines run through the exact same evaluation path.
4. **Pure core, thin shell.** Features, models, metrics and backtests are plain Python/pandas/numpy with no UI or network code. Streamlit, Plotly and HTTP live at the edges.
5. **Everything is a file you can inspect.** Manifests are JSON, metrics are CSV, the ledger is SQLite, caches are CSV + JSON sidecars. The dashboard reads those files; it does not hold hidden state.
6. **The target is a return, not a price.** Models predict `log(close[t+h]/close[t])`. This keeps the learning problem stationary-ish and prevents a model from "predicting" a price by copying today's price.

## 2. Data flow

```text
MarketDataEngine.get_history(interval)                    → MarketData(frame, provider, status, has_ohlc, empty_reason…)
        │  frame: timestamp, open, high, low, close, volume  (validated, UTC-naive, no incomplete bar)
        ▼
features.builder.build_features(frame, feature_cfg)        → FeatureFrame(frame, feature_names, has_ohlc, dropped_for_missing_ohlc…)
        │  each row i: features known at bar i + label = log(close[i+h]/close[i]) + target_date
        ▼
preprocessing.pipeline.chronological_split(n, 0.70, 0.15)  → (train_idx, val_idx, test_idx)  — contiguous, ordered
        │
        ├── forecasting.trainer.train_models(TrainConfig)  → artifacts/models/<run_id>/*, latest.json, metrics_summary.csv
        │
        ├── evaluation.backtest.WalkForwardBacktester      → per-origin predictions for models + baselines → backtest_*.{json,csv}
        │
        └── forecasting.predictor.forecast(model, horizon) → Forecast(predicted_price, interval_low/high, target_date, …)
                    │
                    └── forecasting.tracker.record_forecast → append-only, hash-chained ledger → resolve_predictions later
```

### 2.1 Market data layer (`market/`)

| File | Responsibility |
|------|----------------|
| `base.py` | Canonical schema (`OHLCV_COLUMNS`, `INTERVAL_MINUTES`, `SUPPORTED_INTERVALS`), dataclasses `MarketData` and `SpotTicker`, abstract `MarketDataProvider`, error types (`MarketDataError`, `MarketDataUnavailable`), `utc_now*` helpers. |
| `providers.py` | Four thin adapters returning normalized DataFrames: **Binance** (klines + 24h ticker; BTCUSDT as the USD proxy; paginates 1,000 bars per call), **Kraken** (OHLC + ticker), **Coinbase** (candles + ticker), **CoinGecko** (market chart, close-only → `provides_ohlc = False`). All wrap HTTP errors, rate limits and bad JSON into `MarketDataError`. |
| `engine.py` | `validate_ohlcv()` + `ValidationReport` (rows in/out, dropped invalid/duplicate/incomplete, expected bars, missing bars, warnings). `MarketDataEngine` handles TTL cache read/write, failover across providers, slicing to a bar limit, stale-cache fallback (`stale_cache` status, never silent), and metadata (`cache_info`, `provider_info`, `get_ticker`). |

**Status vocabulary** (shown in the UI and stored in manifests): `live` (primary provider served fresh data), `fallback` (a lower-priority provider served it), `cached` (fresh cache within TTL), `stale_cache` (all providers failed; old cache served with a warning), plus `empty` data with an `empty_reason` when nothing is available.

**Validation rules** (`validate_ohlcv`): required columns, numeric coercion, OHLC completeness and positivity, `high ≥ low` consistency, dedupe on timestamp (keep last), sort, daily timestamp normalisation to midnight UTC, drop the bar still in progress (`bar_open + interval ≤ now`), and gap detection as `expected_bars` vs actual rows. Gaps are **reported, not filled**. `tests/test_market.py` locks this behaviour in with a fake provider chain.

**Why the cache sidecar?** The `.json` next to each cached CSV records provider, label, fetch time, row count, `has_ohlc`, gap counts and warnings. The Data Center can therefore show provenance and freshness without touching the network, and a corrupted or hand-edited cache is ignored safely (the reader catches errors and refetches).

### 2.2 Feature layer (`features/`)

- **`indicators.py`** implements causal indicators as pure functions over pandas Series/DataFrame: simple and exponential moving averages, RSI (Wilder), MACD, Bollinger Bands (%B and bandwidth), ATR, realised volatility, momentum, volume ratio, etc. Every function uses only current and past values (no `shift(-n)`, no centred windows).
- **`builder.py`** assembles the feature matrix from `config/models.yaml → features`: return lags, price-to-SMA/EMA distances, RSI, MACD line/histogram, Bollinger %B/width, ATR %, 20/60-bar volatility, momentum over 5/10/20/60 bars, volume ratios and calendar fields — **30 features on full OHLC history**. If `has_ohlc` is false, high/low-dependent indicators are dropped and recorded rather than imputed; features that need more history than exists are simply absent from the early rows.
  - `build_features(frame, cfg)` → `FeatureFrame(frame, feature_names, has_ohlc, ...)` holding the causal features at each bar (the label is added by the supervised builders below).
  - `make_supervised(ff, horizon)` → `SupervisedDataset` (`X`, `y` = forward log return, origin/target indices and dates) for tabular models; `make_sequences(ff, horizon, seq_len)` and `align_sequences_to_supervised(...)` build the `seq_len × n_features` windows for LSTM / GRU / N-BEATS.
  - `latest_feature_row(ff)` → `(origin_timestamp, origin_close, x_row)` for the most recent complete bar.
  - `latest_sequence(ff, seq_len)` → the trailing `seq_len × n_features` window for sequence models, or a `ValueError` if history is too short.
- **Why relative features?** Price-to-MA distances, returns and ratios are (approximately) scale-free, so patterns learned at $10k remain meaningful at $100k — and it prevents the model from just echoing the price level.

### 2.3 Preprocessing and data quality (`preprocessing/pipeline.py`)

- `chronological_split(n, train_frac=0.70, val_frac=0.15, min_test=1)` returns a `ChronologicalSplit` of contiguous train / validation / test index arrays in time order, and refuses splits that would leave too few samples.
- `clean_ohlcv`, `detect_gaps`, `data_quality_report` and `parse_timestamp` provide dataset-level cleaning, gap listing and a quality summary (used for data that arrives outside the market engine, such as uploaded/legacy frames).
- Feature scaling and imputation live with the models: statistics are computed from the **training rows only** and applied to validation/test — in `trainer.py` for the hold-out evaluation, and again inside every walk-forward refit in `backtest.py`, so the scaler never sees the origin's future.

### 2.4 Models (`models/`)

- **`base.py`** — `BaseForecaster`: `fit(X, y)`, `predict(X)`, `save(path)`, `load(path)` (joblib), `feature_importances()` and metadata (`name`, `label`, `kind`).
- **`tabular.py`** — `SklearnForecaster` wrapping LinearRegression, RandomForestRegressor, XGBRegressor, LGBMRegressor and SVR (RBF). Feature importances are normalized to sum to 1 where the model exposes them (SVR has none and reports `{}` — nothing is fabricated).
- **`deep.py`** — `TorchSequenceForecaster` for LSTM, GRU and N-BEATS, implemented in PyTorch. Sequences are the standardized feature matrix over the last 30 bars; the output is a single forward log return. Training uses early stopping on the tail of the training window (patience 8), a fixed seed and `torch.load(..., weights_only=True)` for safe weight-only loading. Saved payloads include architecture hyperparameters so `load()` reconstructs the correct cell type (covered by a regression test).
- **`registry.py`** — `MODEL_REGISTRY` (name → class/factory), `create_model(name, overrides, seed)`, `resolve_model_names(["all"])`.

All eight share interfaces, so training, backtesting, prediction and persistence are model-agnostic.

### 2.5 Training and prediction (`forecasting/`)

**`trainer.py`** — `TrainConfig` (horizons, models, seed, refresh_data, run id), `train_models()`:
1. fetch/validate market data, build features;
2. for each horizon: chronological split → for each model: fit on train (validation used for early stopping; residual quantiles for intervals) → score train / validation / test → refit a deployable model on all available rows for future forecasting;
3. write per-artifact files under `artifacts/models/<run_id>/`, the run manifest `<run_id>.json`, `latest.json`, and `artifacts/reports/metrics_summary.csv`.

A manifest record holds: model, label, kind, horizon, params, artifact paths, `n_train/n_validation/n_test`, split date ranges, metrics per split, feature-importance (top 15 shares), latest forecast (origin date/close, predicted log return, predicted price, expected % change, target date, interval), fit time.

`load_manifest()` reads `latest.json`; `list_runs()` lists archived manifests for the run-history panel.

**`predictor.py`** — `forecast(model, horizon)` / `forecast_many(model, horizons)`:
- loads the trained artifact for the manifest record;
- takes the newest validated bars (at least 520 days fetched by the dashboard so the 30-bar look-back and 60-bar indicators are covered);
- computes the predicted return and price, and the **80 % interval** from the artifact's stored residual quantiles;
- returns `Forecast` objects carrying origin date/close, target date, horizon, model label, run id, interval and provenance.

**`tracker.py`** — the accountability ledger (SQLite `artifacts/ledger/predictions.db`):
- `FORECAST_FIELDS` (immutable): `created_at` (when the forecast was recorded), `model`, `model_label`, `model_version` (training run id), `horizon`, `origin_date`, `target_date`, `origin_price`, `predicted_price`, `interval_low`, `interval_high`, `interval_coverage`, `interval_basis`, `input_data_until`, `data_source`, `data_status`.
- `record_forecast(forecast)`: idempotent on `(model, model_version, horizon, origin_date)` (a `UNIQUE` constraint backs it up); computes `prev_hash` (last record's hash or `GENESIS_HASH = "0" * 64`) and `record_hash = SHA-256(prev_hash + "|" + canonical_json(payload))` inside a `BEGIN IMMEDIATE` transaction. Returns `(id, created)`.
- `resolve_predictions(ohlcv)`: for every pending record, takes the validated close of the daily bar on `target_date`; if that exact bar is missing the **first available bar after the target date** is used and `actual_date` records the substitution (nothing is interpolated). Records with no bar yet are counted as `waiting_for_data`. Outcome columns (`actual_price`, `actual_date`, `resolved_at`, `abs_error`, `pct_error`, `directional_correct`) are written with `WHERE status='pending'`. Forecast fields and hashes are never touched; resolution is the only update.
- `verify_chain()`: recomputes every link; returns `(ok, [ids of broken rows])`.
- `get_predictions`, `get_predictions_for`, `summary()` (totals, resolved-only MAE/MAPE/directional accuracy, per-model and per-horizon breakdowns).

### 2.6 Evaluation (`evaluation/`)

- **`metrics.py`** — `mae`, `rmse`, `mape` (rows with zero actuals excluded; returns `None` if no valid rows remain), `r2`, `directional_accuracy` (predicted direction vs origin close) and the aggregator `regression_metrics`.
- **`backtest.py`** — `WalkForwardBacktester(feature_frame, horizon, ...)`:
  - builds supervised origins from the feature frame;
  - the initial training window is the first 55 % of supervised samples; after that the window expands by one origin at a time;
  - for a forecast made at supervised origin index `p`, the last usable training row is `train_end = p − horizon` (rows `0 … train_end`) — the **embargo**: a training row is only used if its target date is on or before the forecast origin, so no outcome unknown at origin `p` can leak into the model. At least 10 training rows are required before the first prediction;
  - scalers are fit on that training window only; tabular models refit every `refit_every` (30) origins, deep models every `deep_refit_every` (180);
  - baselines: `naive` (prediction = origin close), `drift` (origin close × exp(mean training log-return × horizon)), `linear_trend` (log-linear OLS trend over the training window extrapolated to the target);
  - returns per-origin predictions plus `backtest_metrics` per series.
- **`run_backtests.py`** — CLI/`run_all_backtests()`: loops horizons × (baselines + models), tolerates a single series' failure without aborting the run, writes `backtest_summary.json`, `backtest_comparison.csv` and `backtest_predictions_h{h}.csv`.

### 2.7 Service and presentation layer

- **`services/dashboard_service.py`** — the only bridge between Streamlit and the core. Cached loaders (`st.cache_data`): `load_manifest`, `load_runs`, `load_backtest_summary`, `load_backtest_predictions`, `load_window`, `load_ticker`; uncached reads: `cache_info`, `legacy_summary`, `tracker_*`. `clear_artifact_caches()` clears the Streamlit caches after CLI runs.
- **`dashboard/ui.py`** — CSS theme injection (`inject_css`), layout primitives (`page_header`, `section`, `kpi`, `note`, `pill`, `esc`) and formatting helpers.
- **`visualization/theme.py` / `charts.py`** — the dark Plotly template and every chart builder (price area, candlestick + overlays + volume + oscillator subplots, forecast path with interval band, leaderboard bars, feature-importance bars, backtest comparison bars, prediction-vs-actual scatter/line, error bars, ledger visuals). Chart functions take DataFrames and return `go.Figure`; they never fetch or compute metrics.
- **`dashboard/views/*.py`** — one module per section (overview, market_analysis, prediction_center, model_lab, backtesting, data_center, tracker_view). They read via the service, arrange widgets and call chart builders.
- **`app.py`** — page config, sidebar (brand, radio navigation, status footer with data source / last bar / status / model run / artifact count / ledger-chain state) and a guarded renderer that shows an actionable error instead of crashing the shell.

## 3. Configuration model

| Layer | File | What lives there |
|-------|------|------------------|
| Environment | `.env` (optional) | symbol, provider order, timeouts, cache TTLs, optional CoinGecko key, seed, artifact/raw-data/config path overrides |
| Settings object | `config/settings.py` | `Settings` dataclass, `get_settings()` (cached), `ensure_directories()`, path resolution (repo-relative by default) |
| Model registry config | `config/models.yaml` | seed, split fractions, horizons, feature windows, 8 model definitions with params, backtest schedule |
| Code registry | `config/registry.py` | cached YAML loading with environment override |

Tests use temporary artifact directories and a small YAML config (`tests/conftest.py: write_fast_config`) through the same `ARTIFACTS_DIR` / `MODEL_CONFIG_PATH` overrides, so no test touches real data.

## 4. Extension guides

### Add a model
1. Implement a forecaster in `models/tabular.py` (wrap an sklearn-style regressor) or `models/deep.py` (subclass the torch forecaster) following `BaseForecaster`.
2. Register it in `models/registry.py` (constructor mapping).
3. Add an entry under `models:` in `config/models.yaml` with `label`, `kind` (`tabular`/`sequence`) and `params`.
4. Add save/load round-trip coverage in `tests/test_models.py`. Training, prediction, the backtest and the dashboard pick it up automatically.

### Add a feature
1. Add a causal function to `features/indicators.py` (trailing windows only) and a test in `tests/test_indicators.py` (truncation invariance).
2. Add it in `features/builder.py: build_features`, guarded by the history required and by `has_ohlc` if it uses high/low.
3. Retrain (`python -m forecasting.train --refresh-data`) and re-run the backtest; update docs with the real numbers.

### Add a provider
1. Subclass `MarketDataProvider` / `_HttpProvider` in `market/providers.py`; implement `fetch_ohlcv` (and `fetch_ticker` if available), set `name`, `label`, `supported_intervals`, `provides_ohlc`.
2. Add it to `PROVIDER_CLASSES`.
3. Add its name to `MARKET_PROVIDERS` (or the default in `settings.py`). Add failover tests with a fake provider in `tests/test_market.py`.

### Change horizons or the backtest schedule
Edit `config/models.yaml` (`horizons`, `backtest.*`) and re-run training and backtests. The dashboard reads horizons from the manifest and summary files, so no UI change is needed.

## 5. Performance notes (reference CPU machine)

| Operation | Time |
|-----------|------|
| Full training (8 models × 3 horizons, 3,418 bars) | ≈ 7 min |
| Full walk-forward backtest (33 series, 1,498–1,511 origins) | 3,777.5 s ≈ 63 min — dominated by Random Forest refits (≈ 420–740 s per horizon) and deep refits (≈ 2–4.5 min per model/horizon) |
| Baselines-only backtest | seconds |
| Test suite (130 tests) | 35–70 s depending on CPU load (67.1 s with background jobs running, 35.3 s idle) |
| Dashboard first render | a few seconds once artifacts exist |

Training parallelizes nothing by default; the backtest is sequential by origin and series. Running the two CLI jobs at the same time is safe for reads but they write to the same `artifacts/reports/` directory, so avoid concurrent report-writing runs.

## 6. What the numbers mean (metric glossary)

| Metric | Definition | Reading it honestly |
|--------|------------|---------------------|
| MAE | mean absolute error in USD | average dollar miss |
| RMSE | root mean squared error in USD | penalises large misses; dominated by high-volatility periods |
| MAPE | mean absolute percentage error, zero actuals excluded | scale-free, comparable across horizons |
| R² (price level) | 1 − SSE/SST of prices | **flattered by autocorrelation**; naive earns ≈ 0.997 at +1 day in the backtest — not a skill measure |
| Directional accuracy | share of forecasts whose sign matches the actual move from origin close | 50 % = coin flip; sample noise is a few percentage points |
| vs naive RMSE | (model RMSE / naive RMSE − 1) | the headline comparison: positive means the model is worse than "no change" |

See [AUDIT.md](AUDIT.md) for the reference values and [USAGE.md](USAGE.md) for how to reproduce them.
