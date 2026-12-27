# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2.0.1] — 2026-12-27

Public-launch follow-up: licence, discoverability and repository polish.

### Added

- **`LICENSE`** — MIT License (© 2026 Sidtyagi001). The README badge, License section, FAQ and At-a-glance row, `llms.txt`, `CONTRIBUTING.md`, `docs/SEO.md`, `docs/AUDIT.md` and `docs/structured-data.json` now reference MIT instead of "not yet chosen".
- **README "At a glance" table** — eight high-intent questions answered in one cell each, with deep links to the full sections.
- **README FAQ restructured** — questions are anchorable `###` headings with self-contained first-sentence answers (definition, accuracy, install commands, licence, ledger, R² artefact …).
- **`docs/SEO.md` for SEO · AEO · AIO** — Answer Engine Optimization and AI Overview / AI assistant guidance: canonical answers, JSON-LD notes, checklist for keeping AI summaries accurate.
- **`docs/structured-data.json`** — Schema.org `SoftwareSourceCode` + `FAQPage` JSON-LD for a future hosted landing page.
- **`docs/images/social-preview.png`** — 1280×640 social preview rendered from `banner.svg`.
- **`.gitattributes`** — legacy CSV and notebook excluded from Linguist language statistics, so the language bar reflects the platform code (Python).

### Changed

- Published to GitHub: `main` pushed to `https://github.com/Sidtyagi001/Bitcoin-Price-Prediction`, commits authored under the owner's GitHub identity.
- GitHub repository About set: description and 20 topics (see `docs/SEO.md` §2); the social preview image still has to be uploaded in Settings.

## [2.0.0] — 2026-12-26

Complete rebuild of the repository from a single notebook and CSV into the **Bitcoin AI — Price Prediction & Market Intelligence Platform**. The original dataset and notebook are preserved unchanged for audit and are no longer used for modelling.

### Added

- **Market data engine** (`market/`) — Binance Spot primary (BTCUSDT as the BTC/USD proxy) with Kraken, Coinbase and CoinGecko failover; schema validation, de-duplication, incomplete-bar removal, gap reporting (never filled), TTL cache with JSON provenance sidecars, clearly labelled stale-cache fallback and explicit errors when no data is available. No API keys required.
- **Causal feature pipeline** (`features/`) — 30 trailing-window features (return lags, SMA/EMA distances, RSI, MACD, Bollinger %B/width, ATR, realised volatility, momentum, volume ratios, calendar effects), automatic reduction when only close data is available, and 30-bar sequence windows for neural models.
- **Eight forecasting models** (`models/`) — Linear Regression, Random Forest, XGBoost, LightGBM, Support Vector Regression, LSTM, GRU and N-BEATS — trained for +1, +7 and +30 days (24 artifacts per run), with versioned artifacts, a manifest (`artifacts/models/latest.json`), `metrics_summary.csv` and the latest forecast per artifact.
- **Leak-free evaluation** — chronological 70/15/15 split, fold-safe scaling, forward-log-return targets, and a walk-forward backtester (`evaluation/backtest.py`) with an embargo (`train_end = origin − horizon`), periodic refits and three baselines (naive, drift, log-linear trend) scored on identical origins.
- **Metrics with safeguards** — MAE, RMSE, MAPE with zero-actual exclusion, R² and directional accuracy.
- **Prediction predictor with empirical 80 % intervals** derived from each model's held-out residuals.
- **Append-only, SHA-256 hash-chained forecast ledger** (`forecasting/tracker.py`, SQLite) — idempotent recording, post-hoc resolution against real daily closes (with target-bar fallback), chain verification, per-model/per-horizon summaries, CSV export.
- **Seven-section Streamlit terminal** (`app.py`, `dashboard/`, `visualization/`, `services/`) — Market Overview, Market Analysis (Candlestick Studio + Technical Dashboard), AI Prediction Center, AI Model Laboratory, Backtesting Laboratory, Data Center, Prediction vs Reality.
- **Test suite** — 130 pytest tests across metrics, indicator causality, features, market engine failover/cache, model persistence, forecasting manifests, tracker integrity and backtest embargo invariants (synthetic data, no network).
- **Documentation** — rewritten `README.md` with real screenshots (`docs/images/`), banner, architecture diagram, results tables and FAQ; `docs/USAGE.md`, `docs/PROJECT_GUIDE.md`, `docs/AUDIT.md`, `docs/SEO.md`, `llms.txt`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`.
- **Screenshot tooling** — `scripts/capture_screenshots.py` (Playwright) used to produce every image in `docs/images/`.
- **Configuration** — `.env.example`, `config/models.yaml`, env-overridable paths (`ARTIFACTS_DIR`, `RAW_DATA_PATH`, `MODEL_CONFIG_PATH`) and cache/seed settings in `config/settings.py`, `pytest.ini`, `requirements.txt` (CPU PyTorch index) and `requirements-dev.txt`.

### Changed

- `bitcoin_dataset.csv` → `data/raw/bitcoin_dataset.csv` (content unchanged; SHA-256 `5fcd3a52e7ef…` pinned in `data/loader.py`).
- `Bitcoin_Price_Prediction(Data_Science).ipynb` → `notebooks/legacy/bitcoin_price_prediction_exploration.ipynb` (content unchanged).
- README replaced (previously a three-line notebook description).
- `.gitignore` extended: virtual environments, `.env`, tool caches, Streamlit secrets and `artifacts/` runtime directories (cache, models, ledger, reports, logs).

### Reference run results (2026-12-26)

- Training run `20261226-085004`: 3,418 daily bars (2017-08-17 → 2026-12-25), 24 artifacts, about 7 minutes on CPU.
- Held-out test RMSE at +1 day: 1,865.8 (Random Forest, best) to 2,091.8 (SVR); +7 days: 5,207.7 (N-BEATS, best) to 6,396.6 (XGBoost); +30 days: 12,286.1 (N-BEATS, best) to 19,361.9 (LightGBM).
- Walk-forward backtest (`backtest_summary.json`, created 2026-12-26T10:24:27Z, 33 series, 3,777.5 s): **no model meaningfully beat the naive baseline** — +1d best model +0.1 % worse than naive; +7d N-BEATS 0.1 % better on RMSE (worse MAE); +30d naive best by ≥ 2.4 %. Directional accuracy ≈ coin flip. This is the honest headline of the release and is documented in the README and `docs/AUDIT.md`.
- Ledger seeded with 24 pending forecasts (targets 2026-12-26, 2027-01-01, 2027-01-24), hash chain intact, 0 resolved (outcomes not yet known).
- `pytest`: 130 passed.

### Not included

- No hosted demo, no exchange/trading integration, no GPU-specific tuning.

_(A `LICENSE` was not part of 2.0.0; the MIT License was added in 2.0.1.)_

## [1.0.0] — 2018 (original upload)

- Initial repository: `bitcoin_dataset.csv` (2010–2018), `Bitcoin_Price_Prediction(Data_Science).ipynb`, short README.
- Legacy issues documented in `docs/AUDIT.md`: target leakage via `btc_market_cap`, 181 zero-price rows, 115 missing cells, severe collinearity, history ends January 2018.
