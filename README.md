![Bitcoin AI — Price Prediction & Market Intelligence Platform](docs/images/banner.svg)

# Bitcoin AI — Price Prediction & Market Intelligence Platform

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](#quick-start)
[![Streamlit 1.69](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)](#quick-start)
[![PyTorch 2.16 CPU](https://img.shields.io/badge/PyTorch-2.16%20CPU-EE4C2C?logo=pytorch&logoColor=white)](#models)
[![Tests: 130 passed](https://img.shields.io/badge/tests-130%20passed-brightgreen)](#testing)
[![Models: 8](https://img.shields.io/badge/models-8-orange)](#models)
[![Horizons: 1d · 7d · 30d](https://img.shields.io/badge/horizons-1d%20%C2%B7%207d%20%C2%B7%2030d-f7931a)](#models)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-style research platform that forecasts Bitcoin at **+1, +7 and +30 days** with **eight machine-learning models**, evaluates them without look-ahead bias (chronological splits plus a rolling walk-forward backtest against naive baselines), and keeps every published forecast in a **tamper-evident, append-only ledger** so predictions can be scored against what actually happened — in a dark, seven-section Streamlit terminal.

> ### ▶ Try it live — no install, no API keys
>
> **[Open the live browser demo →](https://sidtyagi001.github.io/Bitcoin-Price-Prediction/)**
>
> The seven-section terminal also runs as a static site on GitHub Pages, on desktop and mobile. It shows the real reference-run forecasts, model metrics, backtest results and browser-computed indicators on a bundled snapshot (data through 25 Dec 2026); anything that would need a server is clearly simulated and labelled. [What the demo shows](#try-the-live-demo-browser-demo) · [Demo vs installed platform](#demo-vs-installed-platform)

> **What the evidence says (read this first).** In the full leak-free walk-forward backtest over 1,498–1,511 daily forecast origins (November 2022 → December 2026), **no model meaningfully beat the naive "tomorrow's price ≈ today's price" baseline.** At +1 day the best model (Random Forest) was 0.1 % *worse* than naive on RMSE; at +7 days N-BEATS was 0.1 % better on RMSE but worse on MAE; at +30 days the naive baseline beat every model. Directional accuracy sits around a coin flip (44–56 %). That is the honest result, and it is roughly what an efficient, near-random-walk market predicts. The value of this repository is the rigour of the pipeline, the evaluation and the accountability ledger — **not** a promise that Bitcoin can be predicted. See [Results](#results-reference-run).

![Bitcoin AI Terminal — Market Overview (hero)](docs/images/hero.png)

---

## Contents

- [Try the live demo (browser demo)](#try-the-live-demo-browser-demo) — what it is, use cases, real vs simulated
- [Why this project exists](#why-this-project-exists)
- [Features](#features)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Market data and provenance](#market-data-and-provenance)
- [Features and the no-leakage protocol](#features-and-the-no-leakage-protocol)
- [Models](#models)
- [Results (reference run)](#results-reference-run)
- [Quick start](#quick-start)
- [Dashboard guide](#dashboard-guide)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Documentation](#documentation)
- [Limitations and honest caveats](#limitations-and-honest-caveats)
- [FAQ](#faq)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## At a glance

| Question | Short answer |
|----------|--------------|
| **What is this?** | A CPU-only Python research platform with a Streamlit dashboard. It forecasts Bitcoin at +1, +7 and +30 days with eight machine-learning models, evaluates them without look-ahead bias against naive baselines, and scores every published forecast against what actually happened. |
| **Can I try it without installing?** | Yes — **[open the live browser demo](https://sidtyagi001.github.io/Bitcoin-Price-Prediction/)**, no install or API keys. It runs the real reference-run forecasts, indicators and backtest on a bundled 25 Dec 2026 snapshot and labels what is simulated. [Try the live demo](#try-the-live-demo-browser-demo) |
| **Does any model beat the market?** | No. In the leak-free walk-forward backtest no model meaningfully beat the naive "price in `h` days = today's close" baseline, and directional accuracy is a coin flip (44–56 %). [See the backtest](#walk-forward-backtest-the-honest-test). |
| **Which models are included?** | Linear Regression, Random Forest, XGBoost, LightGBM, Support Vector Regression, LSTM, GRU and N-BEATS — 24 trained artifacts per run. [Models](#models) |
| **Where does the data come from?** | Binance Spot public klines (BTCUSDT, used as a BTC/USD proxy, history from 2017-08-17) with Kraken → Coinbase → CoinGecko failover. No API keys. [Data and provenance](#market-data-and-provenance) |
| **How do I install and run it?** | Python 3.11, no API keys, no GPU: `git clone` → `pip install -r requirements.txt` → `python -m forecasting.train --refresh-data` → `python -m streamlit run app.py`. [Quick start](#quick-start) · [Usage guide](docs/USAGE.md) |
| **How long does it take?** | Training ~7 minutes on CPU; full walk-forward backtest ~63 minutes; tests ~1 minute; the dashboard opens in seconds once artifacts exist. |
| **Is it free, and what is the licence?** | Free to run — no paid services, accounts or keys. Code and docs are released under the **MIT License** (© 2026 Sidtyagi001); third-party market data keeps its providers' terms. [License](#license) · [LICENSE](LICENSE) |
| **Is it financial advice?** | No — it is a research and education tool. [Disclaimer](#disclaimer) |

---

## Try the live demo (browser demo)

**▶ [Open the live demo →](https://sidtyagi001.github.io/Bitcoin-Price-Prediction/)** — it runs in any modern desktop or mobile browser. Nothing to install, no API keys, no sign-up, and your clicks stay in your own browser.

**What it is.** A static, zero-build version of the seven-section terminal, served by GitHub Pages from [`docs/`](docs/index.html). It is not a mock-up: the forecast cards, model leaderboard, backtest ranking, candles and indicators all come from the same reference run described in this README (training run `20261227-061947`, data through **25 Dec 2026**, last close **$49,907.12**). The causal indicator math and the SHA-256 ledger hash chain were ported to plain JavaScript and re-checked against the Python implementations, so candles and indicators are computed in your browser from the bundled Binance snapshot rather than pre-rendered.

### Use cases — things you can try in two minutes

- **Check the latest forecast for a model you care about.** Open *AI Prediction Center*, pick N-BEATS and `+7d`, and compare its predicted price, expected change and 80 % interval with Linear Regression.
- **Play with the indicator studio.** In *Market Analysis* switch between `1h / 4h / 1d / 1w` (weekly bars are resampled in your browser), change the look-back window, toggle SMA 20/50, EMA 12/26, Bollinger Bands and volume, and hover candles for OHLC tooltips.
- **See the honest backtest for yourself.** In *Backtesting Laboratory* rank `+1d`, `+7d` and `+30d` by RMSE, MAE, directional accuracy or edge vs naive. Ranked by RMSE, the naive baseline is the top row at `+1d` and `+30d`.
- **Watch a forecast settle.** In *Prediction vs Reality* press **Resolve 8 pending +1d forecasts with sample bar** (the bundled 26 Dec 2026 close, $49,345.75) to score the eight `+1d` forecasts (MAE $665.39, directional accuracy 25 %), then **Verify hash chain**.
- **Record your own ledger entries.** Press **Clear demo ledger**, go to *AI Prediction Center* and press **Record 8 new +1d forecasts in demo ledger**, then resolve them back in *Prediction vs Reality*. **Export CSV** downloads what is stored.
- **Break the chain on purpose.** Edit any saved record through your browser's dev tools and reload: the status pill reports the first altered record (`chain broken at N`), and **Reset to sample ledger** repairs it.
- **Use a shortcut.** The four *Use cases* cards on the overview jump straight to pre-set views (daily tape, model stress test, backtest scoreboard, ledger resolution).

### Demo vs installed platform

Every number presented as a forecast, metric or bar is real output of the reference run. What the static demo cannot do is fetch live prices, retrain models, rerun the 63-minute backtest or write to SQLite, so those parts are simulated in the browser and labelled in the UI:

| Area | Installed platform | Live demo |
|------|--------------------|-----------|
| Market data | Live fetch from Binance with Kraken → Coinbase → CoinGecko failover, cache TTL and stale labelling | Bundled snapshot (`1d`, `4h`, `1h`; `1w` resampled from `1d`); no network calls, no refresh |
| Forecasts | Trained artifacts produce fresh forecasts on demand and record them | Shows the 24 real forecasts of the reference run; "Record … new … forecasts" copies them into the browser ledger |
| Models | Train all 8 models and inspect held-out metrics | Read-only leaderboard, inspector, hyperparameters and stored feature importances from the saved manifest; no retraining |
| Backtest | Full walk-forward run (~63 min on CPU) | Bundled reference-run results (33 series; 1,511 / 1,508 / 1,498 origins for `+1d` / `+7d` / `+30d`) |
| Ledger | Append-only SQLite table in `artifacts/ledger/` | `localStorage` in your browser (key `bitcoin-ai-demo-ledger-v1`), same canonical SHA-256 hash chain, seeded with the 24 pending records. Clearing site data resets it; **Reset to sample ledger** restores the seed |
| Resolving | Pending records resolve against freshly fetched daily closes | Only the one bundled extra complete bar (26 Dec 2026) is available, so only the eight `+1d` forecasts can resolve; `+7d` and `+30d` stay pending. A partial 27 Dec bar is bundled but intentionally excluded |
| Data Center | Cache table, refresh, downloads, processed preview | Bundled snapshots and provenance, integrity checks recomputed in your browser, preprocessing summary and a file list |

**How it is hosted.** The demo is plain HTML, CSS and JavaScript with no build step, no CDN, no external fonts and no third-party scripts: [`docs/index.html`](docs/index.html), [`docs/site.css`](docs/site.css), `demo-core.js`, `charts.js`, `views-main.js`, `views-lab.js`, `app.js` and the JSON snapshots in [`docs/sample/`](docs/sample). To publish it from your own fork, enable **Settings → Pages → Deploy from a branch → `main` / `/docs`** (or copy `docs/` to any static host). Do not open `docs/index.html` straight from disk — browsers block `fetch()` on `file://`, so serve it over HTTP, for example `python -m http.server 8000 --directory docs`.

---

## Why this project exists

The repository began as a single notebook and one CSV (`bitcoin_dataset.csv`, 2010–2018). That dataset has two problems for price prediction: `btc_market_cap ≈ price × supply` sits in the feature set (a target leak that all but hands the answer to any model), and the history ends in January 2018.

This platform rebuilds the idea properly:

- **Live, validated market data** instead of a frozen CSV, with provider failover, explicit provenance and no fabricated gaps.
- **Honest evaluation** — chronological train / validation / test splits, fold-safe preprocessing, and a walk-forward backtest where every origin only sees data available at that moment, scored head-to-head against naive baselines.
- **A real terminal** — seven sections covering market overview, technical analysis, forecasts, model diagnostics, backtests, data provenance and a forecast-vs-reality tracker.
- **Accountability** — a forecast is only worth something if it is written down *before* the outcome. The ledger freezes each forecast, hash-chains it, and resolves it later against the actual daily close.

The legacy dataset and notebook are preserved untouched at `data/raw/bitcoin_dataset.csv` and `notebooks/legacy/` for audit and reference (and shown in the Data Center), but **they are not used to train or evaluate any model**. The full audit is in [docs/AUDIT.md](docs/AUDIT.md).

## Features

- **8 models** — Linear Regression, Random Forest, XGBoost, LightGBM, Support Vector Regression, LSTM, GRU and N-BEATS — trained per horizon (+1d / +7d / +30d) → **24 artifacts** per run, each with a manifest entry, metrics and the latest forecast.
- **Leak-free evaluation** — forward-log-return targets, causal indicators only, scalers fit inside each training window, strict 70/15/15 chronological split, and a **walk-forward backtest** with an explicit embargo (`train_end = origin − horizon`).
- **Naive baselines on equal terms** — naive (last price), drift and log-linear trend are scored on exactly the same origins as the models. This is the comparison that keeps everyone honest.
- **Robust market data engine** — Binance → Kraken → Coinbase → CoinGecko failover, schema validation, de-duplication, incomplete-bar removal, gap counting (never filled with invented bars), on-disk cache with TTL and clearly labelled stale fallback.
- **Empirical prediction intervals** — 80 % intervals derived from each model's own held-out residuals, not hard-coded percentages.
- **Tamper-evident forecast ledger** — append-only SQLite table, SHA-256 hash chain over every immutable forecast field, idempotent recording, post-hoc resolution against the real close, chain verification and CSV export.
- **Premium seven-section dashboard** — dark Plotly terminal: Market Overview, Market Analysis, AI Prediction Center, AI Model Laboratory, Backtesting Laboratory, Data Center, Prediction vs Reality.
- **Transparent artefacts** — `artifacts/models/latest.json`, `artifacts/reports/metrics_summary.csv`, `backtest_summary.json`, `backtest_comparison.csv`, per-origin prediction CSVs, all downloadable or viewable in the app.
- **130 automated tests** (pytest) covering metrics, indicator causality, feature alignment, provider failover/cache/stale behaviour, model persistence, training manifests, ledger integrity and backtest embargo invariants.
- **No API keys, no GPU, no external services** required. Everything runs locally on CPU.

## Screenshots

All screenshots in `docs/images/` are real captures of the running dashboard, taken with `scripts/capture_screenshots.py` (Playwright) against the reference run and the 24-record ledger. Nothing is mocked up.

| Market Overview — live snapshot, regime, structure and latest forecasts |
|:---:|
| ![Market Overview](docs/images/dashboard-overview.png) |

| Market Analysis — candlestick studio with volume, moving averages and Bollinger Bands |
|:---:|
| ![Market Analysis](docs/images/market-analysis.png) |

| Technical Dashboard — EMA/SMA overlays with RSI and MACD |
|:---:|
| ![Technical indicators](docs/images/technical-indicators.png) |

| AI Prediction Center — multi-horizon forecast, empirical 80 % interval, model track record |
|:---:|
| ![AI Prediction Center](docs/images/prediction-center.png) |

| AI Model Laboratory — held-out test leaderboard, inspector and attributions |
|:---:|
| ![Model comparison](docs/images/model-comparison.png) |

| Backtesting Laboratory — walk-forward results vs naive baselines, with drill-downs |
|:---:|
| ![Backtesting Laboratory](docs/images/backtesting.png) |

| Prediction vs Reality — append-only, hash-chained ledger of recorded forecasts |
|:---:|
| ![Prediction tracker](docs/images/prediction-tracker.png) |

| Data Center — cache state, provenance, validation report and raw data preview |
|:---:|
| ![Data Center](docs/images/data-center.png) |

## Architecture

```mermaid
flowchart LR
    subgraph EXT["Public market data · no API key"]
        B["Binance Spot<br/>BTCUSDT (USD proxy)"]
        K["Kraken"]
        C["Coinbase"]
        G["CoinGecko<br/>close-only"]
    end

    EXT -->|"failover chain"| ME["Market Data Engine<br/>validate · dedupe · gap report · cache"]
    ME --> CACHE[("artifacts/cache")]
    ME --> FE["Feature Builder<br/>causal indicators + return lags"]

    LEGACY["data/raw/bitcoin_dataset.csv<br/>legacy · audit only"] -.-> DC

    FE --> PRE["Preprocessing<br/>fold-safe scaling · chronological split"]
    PRE --> TR["Trainer<br/>8 models × +1 / +7 / +30 days"]
    TR --> ART[("artifacts/models<br/>latest.json + 24 artifacts")]
    TR --> REP[("artifacts/reports<br/>metrics_summary.csv")]

    FE --> BT["Walk-Forward Backtester<br/>embargo · refits · 3 baselines"]
    BT --> REP

    ART --> PRED["Predictor<br/>forecast path + 80% intervals"]
    CACHE --> PRED
    PRED --> LEDGER[("Prediction Ledger<br/>append-only · SHA-256 chain")]
    ME -->|"resolve after target close"| LEDGER

    ART --> SVC["Dashboard service layer<br/>cached loaders"]
    REP --> SVC
    LEDGER --> SVC
    CACHE --> SVC
    SVC --> UI["Streamlit Terminal<br/>7 sections"]
```

Pipeline in one sentence: **providers → validation/cache → causal features → chronological split → training → artifacts + metrics → (a) forecasts & ledger, (b) walk-forward backtest, (c) dashboard**. A deeper walkthrough of every module lives in [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).

## Market data and provenance

| Aspect | Behaviour |
|--------|-----------|
| Primary source | Binance Spot public REST klines, pair `BTCUSDT`. USDT is a USD-pegged stablecoin, so it is used as a **BTC/USD proxy** and labelled `BTC/USD` in the UI. Cached history starts **2017-08-17**, the first BTCUSDT daily bar. |
| Failover | `binance → kraken → coinbase → coingecko` (override with `MARKET_PROVIDERS`). The manifest and every screen show which provider actually served the data and whether it was `live`, `fallback`, `cached` or `stale`. |
| CoinGecko caveat | CoinGecko provides closes only. When it is the only reachable provider, `has_ohlc = False`, and high/low-based indicators (ATR, Bollinger, etc.) are dropped automatically through the feature pipeline — never invented. |
| Validation | UTC timestamps, sorted and de-duplicated; rows with missing/non-positive OHLC, `high < low` or inconsistent ranges are dropped; the in-progress bar is dropped; missing bars are counted and reported as gaps. No forward-filling. |
| Caching | `artifacts/cache/ohlcv_BTCUSD_<interval>.csv` + JSON sidecar (provider, fetch time, rows, validation report, warnings). Daily TTL 360 min, intraday TTL 15 min. After TTL expiry, if every provider fails, the stale cache is served and **labelled stale**. If there is no cache, the app raises an explicit error instead of fabricating data. |
| Spot ticker | `artifacts/cache/spot_BTCUSD.json` — latest price, 24 h change, 24 h high/low for the overview header. |
| Reference dataset | 3,418 daily bars, 2017-08-17 → 2026-12-25, 0 missing bars, 0 dropped rows at the last refresh. |

On the reference machine, the last complete daily bar available for the reference run was **2026-12-25, close $49,907.12**.

## Features and the no-leakage protocol

The supervised task is deliberately hard to cheat: **predict the forward log return** `log(close[t+h] / close[t])` and reconstruct `predicted_price = close[t] × exp(predicted_log_return)`.

- **Causal features only** — every indicator at bar `t` uses bars `≤ t`: return lags (1, 2, 3, 5, 10), SMA (10, 20, 50) and EMA (12, 26) distances, RSI(14), MACD (12, 26, 9) line/histogram, Bollinger (20, 2σ) %B and width, ATR(14), 20/60-bar realised volatility, momentum (5, 10, 20, 60), volume vs its 20-bar average, and calendar effects. **30 features** on full OHLC history; reduced automatically when only close data is available.
- **Sequence models** consume the last **30 bars** of the standardised feature matrix instead of a single row.
- **Chronological split** — 70 % train / 15 % validation / 15 % test of the supervised samples, never shuffled. The test window is scored once: in the reference run it covers **2025-08-07 → 2026-12-25** (505 daily samples, 2,349 train, 503 validation).
- **Fold-safe preprocessing** — imputation and standardisation statistics are fit on the training fold only and applied to validation/test, and the same discipline is repeated inside every backtest refit.
- **Early stopping and interval width** for neural models come from the tail of the training window (or the validation split during training), never from the test window or future data.
- **Walk-forward backtest** — an expanding training window starts with the first 55 % of history; for each origin `t` the model predicts the close at `t + h` using features computed only from bars `≤ t`; training rows whose target falls after the origin are embargoed (`train_end = t − h`). Tabular models refit every 30 bars, deep models every 180 bars. Naive, drift and log-linear-trend baselines see the same origins and never refit.
- **Metrics with safeguards** — MAE, RMSE, MAPE (rows with zero actuals excluded, reported as `None` if none remain), R² and directional accuracy vs the origin close.

The causality and embargo rules are enforced by tests, not just by convention (`tests/test_indicators.py` checks truncation invariance and `tests/test_backtest.py` checks that scaling all prices after an origin by 2× leaves earlier predictions unchanged).

## Models

| Family | Models | Implementation | Target | Input |
|--------|--------|----------------|--------|-------|
| Linear | **Linear Regression** | `scikit-learn` | forward log return | tabular features (scaled) |
| Trees / ensembles | **Random Forest** (400 trees, depth 8) | `scikit-learn` | forward log return | tabular features |
| | **XGBoost** (500 trees, depth 4, lr 0.03) | `xgboost` | forward log return | tabular features |
| | **LightGBM** (500 trees, 15 leaves, lr 0.03) | `lightgbm` | forward log return | tabular features |
| Kernel | **Support Vector Regression** (RBF, C 0.5) | `scikit-learn` | forward log return (scaled) | tabular features |
| Deep sequence | **LSTM** (hidden 32) | `torch` | forward log return | last 30 bars × features |
| | **GRU** (hidden 32) | `torch` | forward log return | last 30 bars × features |
| | **N-BEATS** (2 blocks, hidden 64) | `torch` | forward log return | last 30 bars × features |

All hyperparameters, the 30-bar look-back and the backtest schedule live in [`config/models.yaml`](config/models.yaml). Deep models are small on purpose so the whole suite trains on CPU: the reference run trained all 24 artifacts in about **7 minutes**.

## Results (reference run)

Everything in this section comes from one reproducible run on the reference machine:

| | |
|---|---|
| **Training run** | `20261226-085004` · created `2026-12-26T08:57:08Z` · code `a8e1bb1` |
| **Data** | Binance Spot (BTC/USDT as BTC/USD proxy), 3,418 daily bars, 2017-08-17 → 2026-12-25, `has_ohlc = true`, 0 missing bars |
| **Artifacts** | 24 (8 models × horizons +1, +7, +30 days) · 30 features · look-back 30 |
| **Test window** | 2025-08-07 → 2026-12-25 · 505 samples (train 2,349 · validation 503) |
| **Latest forecast origin** | 2026-12-25 · close $49,907.12 |

### Held-out test split (real numbers, not rounded up)

| Horizon | Model | RMSE (USD) | MAE (USD) | MAPE | R² (price level)* | Directional acc. |
|--------:|-------|-----------:|----------:|-----:|------------------:|-----------------:|
| +1d | Random Forest | 1,865.8 | 1,323.9 | 1.70 % | 0.990 | 51.1 % |
| +1d | LSTM | 1,882.1 | 1,328.5 | 1.70 % | 0.990 | 47.3 % |
| +1d | GRU | 1,888.2 | 1,332.6 | 1.71 % | 0.990 | 47.9 % |
| +1d | Linear Regression | 1,901.5 | 1,374.7 | 1.75 % | 0.990 | 50.7 % |
| +1d | N-BEATS | 1,905.7 | 1,357.0 | 1.74 % | 0.990 | 47.9 % |
| +1d | XGBoost | 1,993.4 | 1,417.1 | 1.80 % | 0.989 | 49.7 % |
| +1d | LightGBM | 2,027.3 | 1,454.4 | 1.85 % | 0.988 | 50.1 % |
| +1d | Support Vector Regression | 2,091.8 | 1,504.4 | 1.91 % | 0.988 | 50.3 % |
| +7d | N-BEATS | 5,207.7 | 3,852.9 | 4.94 % | 0.923 | 49.4 % |
| +7d | GRU | 5,222.4 | 3,853.2 | 4.97 % | 0.923 | 44.6 % |
| +7d | LSTM | 5,244.2 | 3,869.2 | 4.99 % | 0.922 | 43.7 % |
| +7d | Linear Regression | 5,424.7 | 4,126.0 | 5.22 % | 0.917 | 49.6 % |
| +7d | Random Forest | 5,635.7 | 4,120.1 | 5.24 % | 0.910 | 48.8 % |
| +7d | Support Vector Regression | 5,712.8 | 4,298.6 | 5.49 % | 0.907 | 52.0 % |
| +7d | LightGBM | 6,273.4 | 4,566.1 | 5.79 % | 0.888 | 48.6 % |
| +7d | XGBoost | 6,396.6 | 4,624.7 | 5.87 % | 0.884 | 45.6 % |
| +30d | N-BEATS | 12,286.1 | 9,371.9 | 12.96 % | 0.561 | 45.2 % |
| +30d | GRU | 12,439.0 | 9,499.5 | 13.15 % | 0.550 | 44.4 % |
| +30d | LSTM | 12,615.1 | 9,639.9 | 13.35 % | 0.538 | 43.2 % |
| +30d | Linear Regression | 15,115.0 | 11,803.4 | 15.75 % | 0.336 | 44.6 % |
| +30d | XGBoost | 16,446.7 | 12,601.4 | 16.15 % | 0.214 | 51.6 % |
| +30d | Support Vector Regression | 17,381.1 | 13,006.1 | 16.41 % | 0.122 | 48.2 % |
| +30d | Random Forest | 17,474.5 | 13,081.8 | 16.68 % | 0.113 | 50.0 % |
| +30d | LightGBM | 19,361.9 | 13,853.0 | 17.61 % | −0.090 | 55.0 % |

\* **R² here is measured on price levels and is flattered by autocorrelation.** When BTC trades near $50k–$90k, "tomorrow ≈ today" already explains almost all variance (the naive baseline gets R² = 0.997 in the backtest). It is not evidence of predictive skill — the backtest below is the number that matters. Model ranking within a horizon is by RMSE; the full table is in `artifacts/reports/metrics_summary.csv`.

Observations from the test window:

- At **+1 day** everything clusters around 1.7 % MAPE — hard to separate from noise, and the tree/linear models are not meaningfully better than the neural ones.
- At **+7 and +30 days** the three sequence models (N-BEATS, GRU, LSTM) clearly lead, and tree ensembles degrade fastest at long horizons.
- **Directional accuracy is around 50 % everywhere** — the models capture volatility and level, not direction.

### Walk-forward backtest (the honest test)

Run with the full configuration: 8 models + 3 baselines × 3 horizons = **33 series**, 3,418 daily bars through 2026-12-25, 1,498–1,511 forecast origins each, **3,777.5 s (63.0 min) wall-clock on CPU** (report `created_at 2026-12-26T10:24:27Z`). Every origin predicts forward using only data available at that origin; baselines are scored on the same origins.

**+1 day — 1,511 origins, 2022-11-05 → 2026-12-24** (tabular models: 51 refits; deep models: 9 refits)

| Rank | Series | RMSE (USD) | MAE (USD) | MAPE | Directional acc. | vs naive RMSE |
|-----:|--------|-----------:|----------:|-----:|-----------------:|--------------:|
| 1 | **Naive (last price)** — baseline | **1,665.9** | **1,099.9** | **1.72 %** | 49.9 % | — |
| 2 | Random Forest | 1,667.9 | 1,105.2 | 1.73 % | 50.0 % | +0.1 % |
| 3 | Drift — baseline | 1,668.1 | 1,102.2 | 1.72 % | 49.9 % | +0.1 % |
| 4 | GRU | 1,668.6 | 1,103.4 | 1.72 % | 50.4 % | +0.2 % |
| 5 | LSTM | 1,674.6 | 1,106.8 | 1.73 % | 49.3 % | +0.5 % |
| 6 | N-BEATS | 1,675.0 | 1,116.1 | 1.74 % | 50.5 % | +0.5 % |
| 7 | Linear Regression | 1,688.0 | 1,135.6 | 1.79 % | 50.2 % | +1.3 % |
| 8 | XGBoost | 1,723.7 | 1,158.0 | 1.82 % | 48.8 % | +3.5 % |
| 9 | LightGBM | 1,753.3 | 1,178.5 | 1.85 % | 49.7 % | +5.2 % |
| 10 | Support Vector Regression | 1,807.2 | 1,220.9 | 1.95 % | 51.0 % | +8.5 % |
| 11 | Linear trend (log price) — baseline | 27,022.4 | 21,649.1 | 41.32 % | 49.4 % | +1,522 % |

**+7 days — 1,508 origins** (tabular: 51 refits; deep: 9 refits)

| Rank | Series | RMSE (USD) | MAE (USD) | MAPE | Directional acc. | vs naive RMSE |
|-----:|--------|-----------:|----------:|-----:|-----------------:|--------------:|
| 1 | N-BEATS | **4,309.6** | 3,036.4 | 4.83 % | 50.7 % | **−0.1 %** |
| 2 | **Naive (last price)** — baseline | 4,314.4 | **3,025.3** | **4.80 %** | 51.6 % | — |
| 3 | Drift — baseline | 4,354.3 | 3,055.9 | 4.85 % | 51.6 % | +0.9 % |
| 4 | LSTM | 4,356.7 | 3,056.8 | 4.85 % | 52.9 % | +1.0 % |
| 5 | GRU | 4,358.3 | 3,055.8 | 4.84 % | 49.9 % | +1.0 % |
| 6 | Linear Regression | 4,452.3 | 3,232.5 | 5.19 % | 50.0 % | +3.2 % |
| 7 | Random Forest | 4,504.9 | 3,215.8 | 5.12 % | 49.8 % | +4.4 % |
| 8 | XGBoost | 4,892.4 | 3,495.7 | 5.53 % | 51.9 % | +13.4 % |
| 9 | Support Vector Regression | 4,901.6 | 3,521.5 | 5.59 % | 51.7 % | +13.6 % |
| 10 | LightGBM | 4,928.8 | 3,553.4 | 5.64 % | 52.5 % | +14.2 % |
| 11 | Linear trend (log price) — baseline | 27,296.1 | 21,864.2 | 41.67 % | 49.5 % | +533 % |

**+30 days — 1,498 origins** (tabular: 50 refits; deep: 9 refits)

| Rank | Series | RMSE (USD) | MAE (USD) | MAPE | Directional acc. | vs naive RMSE |
|-----:|--------|-----------:|----------:|-----:|-----------------:|--------------:|
| 1 | **Naive (last price)** — baseline | **9,675.7** | **6,989.7** | **11.16 %** | **56.1 %** | — |
| 2 | N-BEATS | 9,909.6 | 7,240.0 | 11.80 % | 51.5 % | +2.4 % |
| 3 | GRU | 9,920.5 | 7,167.3 | 11.58 % | 53.7 % | +2.5 % |
| 4 | LSTM | 9,959.3 | 7,211.3 | 11.61 % | 52.9 % | +2.9 % |
| 5 | Drift — baseline | 10,024.6 | 7,202.0 | 11.51 % | 56.1 % | +3.6 % |
| 6 | Linear Regression | 10,864.7 | 8,092.6 | 12.85 % | 52.5 % | +12.3 % |
| 7 | Random Forest | 12,453.2 | 9,122.4 | 14.55 % | 43.7 % | +28.7 % |
| 8 | Support Vector Regression | 12,501.0 | 9,243.4 | 14.56 % | 51.5 % | +29.2 % |
| 9 | XGBoost | 13,007.5 | 9,601.7 | 15.33 % | 48.0 % | +34.4 % |
| 10 | LightGBM | 14,069.9 | 10,133.2 | 15.85 % | 50.1 % | +45.4 % |
| 11 | Linear trend (log price) — baseline | 28,270.3 | 22,654.8 | 42.76 % | 55.1 % | +192 % |

**How to read this.** Baseline row is in **bold** only when it wins. The naive baseline (predict that the price in `h` days equals today's close) is the best or statistically tied-best series at every horizon; the only model that edges it on any metric is N-BEATS at +7 days on RMSE, by 4.8 dollars on a ~4,300 RMSE, while losing on MAE. The deep sequence models are consistently the closest contenders at +7 / +30 days, and the tree ensembles are the furthest behind at +30 days. The log-linear trend baseline is included as a deliberately naive extrapolator and is catastrophic in a market that fell from its highs — a useful reminder that "trend" baselines are not strawmen to beat easily.

In short: **treat every forecast from this platform as a conditional statistical estimate with wide uncertainty, not as an edge.** The tracker in section 07 exists to keep score honestly as real future outcomes arrive.

### Prediction vs Reality ledger (state at delivery)

The ledger at `artifacts/ledger/predictions.db` currently holds **24 pending records** (8 models × 3 horizons) created from the 2026-12-25 close, with target dates 2026-12-26, 2027-01-01 and 2027-01-24. **0 records are resolved** — those dates are in the future, and this project does not fabricate outcomes. The hash chain verifies as intact. After those dates pass and new daily bars are fetched, **Resolve pending forecasts** scores them; metrics on the tracker show `n/a` until then, by design.

## Quick start

**Prerequisites:** Python 3.11 (tested; 3.10+ expected to work), ~2 GB free disk, no GPU, no API keys.

**In a hurry?** [Open the live browser demo](https://sidtyagi001.github.io/Bitcoin-Price-Prediction/) — nothing to install. Everything below sets up the full platform locally.

```bash
git clone https://github.com/Sidtyagi001/Bitcoin-Price-Prediction.git
cd Bitcoin-Price-Prediction

python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate

pip install -r requirements.txt

# 1) Train all 8 models x 3 horizons on validated daily data (~7 min on CPU)
python -m forecasting.train --refresh-data

# 2) Walk-forward backtest vs naive baselines (full run ~60 min on CPU; see tips below to go faster)
python -m evaluation.run_backtests

# 3) Launch the terminal
python -m streamlit run app.py
```

Open <http://localhost:8501> (or the URL Streamlit prints). The sidebar footer shows the live data source, last daily bar, model run id, artifact count and ledger-chain status.

Faster ways to explore:

```bash
python -m evaluation.run_backtests --horizons 1 --baselines-only       # seconds
python -m evaluation.run_backtests --horizons 7 --models linear_regression random_forest
python -m forecasting.train --models linear_regression --horizons 1    # quick smoke train
```

Requirements: Python 3.11 · `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `torch` (CPU wheel via `--extra-index-url`), `streamlit`, `plotly`, `requests`, `python-dotenv`, `PyYAML`. Dev/test: `pytest`, `playwright` (`requirements-dev.txt`).

## Dashboard guide

| # | Section | What you see and do |
|---|---------|---------------------|
| 01 | **Market Overview** | Live spot ticker (price, 24 h change/volume/high/low), 7-day and 30-day change, trend regime, RSI(14), 30-day annualised realised volatility, drawdown from the 1-year high, data-provenance pill, interactive price history (`90D/180D/365D/All`), market-structure table and the newest run's latest forecasts. |
| 02 | **Market Analysis** | *Candlestick Studio* (1h / 4h / 1d / 1w, look-back bars, SMA 20/50 and Bollinger overlays, volume) and *Technical Dashboard* (EMA 12/26, SMA, Bollinger, RSI, MACD) plus an indicator snapshot. **Refresh data** forces a re-fetch. |
| 03 | **AI Prediction Center** | Pick a model and horizons; see predicted price, expected % change and an empirical 80 % interval, the forecast path on recent price, metadata (origin close, version, input data through), the model's held-out track record and its ledger history. **Generate & record in ledger** freezes the forecasts in the tracker. |
| 04 | **AI Model Laboratory** | Leaderboard on the chronological test split (RMSE, MAE, MAPE, R², directional accuracy), per-model inspector (parameters, split windows, metrics, feature attributions), scorecard across horizons, the causal feature set and training-run history. |
| 05 | **Backtesting Laboratory** | Walk-forward run summary, model-vs-baseline ranking per horizon and metric, prediction drill-down (actual close vs predicted price per target date), cross-horizon RMSE chart, CSV download. |
| 06 | **Data Center** | Cache table per interval (state, provider, rows, first/last bar, missing bars, granularity), **Refresh daily history now**, **Clear dashboard caches**, validated OHLCV download, processed-data preview with validation report, legacy dataset summary and generated-artifact inventory. |
| 07 | **Prediction vs Reality** | **Resolve pending forecasts**, **Re-verify hash chain**, KPI cards (recorded / pending / resolved / MAE / MAPE / directional accuracy on resolved only), predicted-vs-actual charts once records resolve, ledger explorer with status / model / horizon filters and CSV export. |

For a full task-by-task walkthrough (recording and resolving forecasts, refreshing data, troubleshooting) see [docs/USAGE.md](docs/USAGE.md).

## Configuration

- **Environment** (`.env`, optional — see [`.env.example`](.env.example)): `BTC_SYMBOL`, `MARKET_PROVIDERS`, `MARKET_HTTP_TIMEOUT`, `CACHE_TTL_INTRADAY_MINUTES`, `CACHE_TTL_DAILY_MINUTES`, `COINGECKO_API_KEY` (optional, rate limits only), `RANDOM_SEED`, `ARTIFACTS_DIR`, `RAW_DATA_PATH`, `MODEL_CONFIG_PATH`.
- **Models, features, splits, backtest schedule**: [`config/models.yaml`](config/models.yaml).
- **Paths, logging, validation settings**: [`config/settings.py`](config/settings.py).

No secret is required anywhere. `.env` is gitignored; never commit keys.

## Project structure

```text
.
├── app.py                        # Streamlit entry point (7-section navigation)
├── config/                       # settings.py, models.yaml, registry.py, logging
├── market/                       # providers.py, engine.py (failover, validation, cache), base.py
├── features/                     # indicators.py (causal), builder.py (feature matrix)
├── preprocessing/                # fold-safe scaling, chronological_split
├── models/                       # tabular.py, deep.py (LSTM/GRU/N-BEATS), registry.py
├── forecasting/                  # trainer.py, predictor.py, tracker.py (ledger), train.py CLI
├── evaluation/                   # metrics.py, backtest.py, run_backtests.py CLI
├── dashboard/                    # ui.py + views/ for the seven sections
├── visualization/                # charts.py (Plotly), theme.py
├── services/                     # dashboard_service.py (cached loaders)
├── scripts/capture_screenshots.py
├── tests/                        # 130 pytest tests (synthetic data, no network)
├── data/raw/bitcoin_dataset.csv  # preserved legacy dataset (audit only)
├── notebooks/legacy/             # preserved original notebook (audit only)
├── docs/                         # AUDIT, PROJECT_GUIDE, USAGE, SEO, images/
│   ├── index.html · site.css · demo-core.js · charts.js · views-main.js · views-lab.js · app.js  # live browser demo
│   └── sample/                   # bundled JSON snapshot + reference-run outputs for the demo
├── artifacts/                    # runtime: cache/, models/, ledger/, reports/, logs/ (gitignored)
├── llms.txt · README.md · CONTRIBUTING.md · SECURITY.md · CODE_OF_CONDUCT.md · CHANGELOG.md
└── requirements.txt · requirements-dev.txt · pytest.ini · .env.example
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

**Result at delivery: `130 passed`** on CPU (Python 3.11.16, pytest 9.2.0) — 35.25 s on the final verification run and 67.06 s on the earlier run while heavy jobs were in the background; wall-clock varies with machine load. The suite is hermetic: synthetic OHLCV, temporary artifacts directories, tiny models, no network access and no writes to your real `artifacts/`.

| Test module | What it protects |
|-------------|------------------|
| `test_metrics.py` | MAE / RMSE / MAPE (zero-actual safeguard) / R² / directional accuracy |
| `test_indicators.py` | Indicator correctness and **causality** (truncation invariance, no look-ahead) |
| `test_features.py` | Feature alignment, NaN handling, sequence building, chronological split rules |
| `test_market.py` | Provider failover, cache TTL, stale-cache labelling, no-fabrication error, validation/gap reporting, corrupt cache tolerance |
| `test_models.py` | All 8 models fit/predict/persist, save-load round-trips, deep `cell`-type regression |
| `test_forecasting.py` | Full mini training run: manifest, 16 artifacts, split ordering, forecaster + ledger round trip |
| `test_tracker.py` | Append-only, idempotent recording, hash chain, tamper detection, post-hoc resolution, summary |
| `test_backtest.py` | Baselines, drift formula, refit schedule, **embargo scaling-invariance**, deep walk-forward, report files |

## Documentation

| Document | What is inside |
|----------|----------------|
| [docs/index.html](docs/index.html) | Live browser demo (GitHub Pages): seven views on a bundled snapshot, browser-computed indicators, clearly simulated non-browser features and a browser-local hash-chained ledger |
| [docs/USAGE.md](docs/USAGE.md) | Task guide: install, train, backtest, dashboard tour, record/resolve forecasts, data & caching, CLI reference, Python API, troubleshooting |
| [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) | Architecture and module-by-module walkthrough, design decisions, data flow, how to extend models/features/providers |
| [docs/AUDIT.md](docs/AUDIT.md) | Audit of the legacy dataset (leakage, sparsity, VIF), evaluation audit, backtest findings, known limitations, reproducibility log |
| [docs/SEO.md](docs/SEO.md) | Discoverability notes (SEO · AEO · AIO): keywords, GitHub description and topics, social preview, canonical answers, JSON-LD guidance |
| [docs/structured-data.json](docs/structured-data.json) | Schema.org JSON-LD (`SoftwareSourceCode` + `FAQPage`) for a future hosted landing page |
| [llms.txt](llms.txt) | Machine-readable project summary for LLM agents |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Ground rules (no fabricated numbers, no leakage), dev setup, PR checklist |
| [SECURITY.md](SECURITY.md) | Threat model, what is stored, how to report vulnerabilities |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Contributor Covenant 2.1 |
| [CHANGELOG.md](CHANGELOG.md) | Version history of the platform rebuild |

## Limitations and honest caveats

1. **No model beats the naive baseline in any economically meaningful way** in the walk-forward backtest. The platform documents this rather than hiding it. R² on price levels is high mostly because prices are autocorrelated.
2. **Directional accuracy ≈ 50 %.** Forecasts describe a likely range, not a likely direction.
3. **BTC/USDT is used as a BTC/USD proxy** (Binance primary). USDT de-pegging episodes, exchange outages or listing changes are not modelled. History therefore starts in August 2017 and excludes earlier cycles.
4. **Provider dependence.** Data comes from public endpoints without SLA; rate limits or outages trigger failover, and if everything fails the app serves a clearly labelled stale cache rather than fresh numbers. CoinGecko fallback lacks OHLC, so high/low features are dropped automatically.
5. **CPU-only reference run.** Deep models are intentionally small (hidden 32–64) and train quickly; larger networks or GPU training could change the results in either direction and would need a fresh full evaluation.
6. **Backtest protocol approximations.** Expanding-window refits (every 30 bars for tabular models, every 180 for deep models) are a compromise between statistical purity and CPU time; results do not model trading fees, slippage, funding or position sizing because this is not a trading strategy.
7. **Tracker sample size.** The ledger currently holds only pending forecasts (targets 2026-12-26 → 2027-01-24). Resolved-sample statistics will be tiny and noisy for a long time; 8 models × 30 days is a handful of outcomes, not a track record.
8. **No stationarity guarantees.** Relationships learned on 2017–2024 data may not persist; regime change is the norm in crypto.
9. **Not investment advice, not a trading system.** See the disclaimer below.
10. **Licence scope.** Code and documentation are MIT-licensed; market data fetched at runtime stays subject to its providers' terms, and the legacy CSV is included unchanged for audit — see [License](#license).

## FAQ

Each question below is answered in its first sentence so it can be read (or quoted by a search engine or AI assistant) on its own.

### What is Bitcoin AI — Price Prediction & Market Intelligence Platform?

It is a Python research platform with a Streamlit dashboard that forecasts Bitcoin at +1, +7 and +30 days using eight machine-learning models, backtests them without look-ahead bias against naive baselines, and records every published forecast in an append-only, SHA-256 hash-chained ledger so each prediction can be scored against what actually happened. It runs on CPU, needs no API keys, and is a research and education tool — not a trading system.

### How accurate are the Bitcoin price forecasts?

Not accurate enough to trade on. In the walk-forward backtest directional accuracy is a coin flip (roughly 44–56 %), and no model meaningfully beat the naive "no change" baseline. At +1 day the best models and the naive baseline all sit near 1.7 % MAPE; at +7 days the error is about 4.8–5.6 %; at +30 days it is about 11–16 %. The [Results](#results-reference-run) section lists every number.

### How do I install and run it?

Install Python 3.11, then run these commands from a terminal (no API keys, no GPU, about 2 GB of free disk):

```bash
git clone https://github.com/Sidtyagi001/Bitcoin-Price-Prediction.git
cd Bitcoin-Price-Prediction
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   ·   macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m forecasting.train --refresh-data     # train 8 models x 3 horizons, ~7 min on CPU
python -m streamlit run app.py                 # open http://localhost:8501
```

The full walk-through (including the walk-forward backtest and the dashboard tour) is in [Quick start](#quick-start) and [docs/USAGE.md](docs/USAGE.md).

### Do I need an API key or account?

No. All market data comes from public endpoints. An optional CoinGecko demo key only raises rate limits.

### Is it free, and can I reuse the code?

It is free to run — there are no paid services, accounts or keys — and the code and documentation are released under the [MIT License](LICENSE) (© 2026 Sidtyagi001). You may use, modify and redistribute them, including commercially, as long as the copyright and permission notice are kept. Third-party market data fetched at runtime remains subject to its providers' terms. See [License](#license).

### Why does the history start in August 2017?

That is the first daily bar of Binance's BTCUSDT pair, the primary provider. The legacy dataset starts in 2010, but it is not used for training (see [docs/AUDIT.md](docs/AUDIT.md)).

### Why is the legacy `bitcoin_dataset.csv` not used for training?

Because it leaks the answer. `btc_market_cap` is price × circulating supply, so it correlates with price at r = 0.99978 and hands any model the target; the file also has 181 zero-price rows, 115 missing cells, extreme collinearity (VIF up to ~8,500) and ends in January 2018. It is preserved unchanged for audit only — see [docs/AUDIT.md](docs/AUDIT.md).

### Why does the dashboard show forecasts from Linear Regression in the screenshots?

It is simply the first model in the selector. The Prediction Center lets you switch between all eight models and any subset of horizons.

### Why does the tracker show zero resolved predictions?

Because forecasts were recorded on 2026-12-26 with target dates in the future (2026-12-26, 2027-01-01, 2027-01-24). A forecast can only be scored after its target day's close exists. Come back after those dates and press **Resolve pending forecasts** — the tracker will show metrics then.

### What happens if I press "Generate & record in ledger" twice?

Nothing is duplicated. A record is unique per model, horizon, origin date and model version (the training run id); repeats are ignored and reported as "already present". Re-recording after retraining counts as a new version, because it is a different model.

### What if the target date's daily bar is missing when I resolve?

The ledger uses the first validated bar after the target date and records that substitution in `actual_date`; it never interpolates. If no later bar exists yet, the record stays pending and is reported as waiting for data.

### Can someone edit the ledger to hide a bad prediction?

Any edit to a forecast field breaks the SHA-256 hash chain, and `Re-verify hash chain` (and the sidebar) flags the exact record. Deleting records from the end is detectable by comparing against backups; the chain is tamper-evident, not tamper-proof against someone who rewrites the whole database. Resolution fields (actual outcome) are the only columns the app ever updates, and only once, after the fact.

### Why does the backtest differ from the held-out test table?

Different samples. The test split is one fixed window (2025-08 → 2026-12, 505 days), while the backtest averages ~1,500 rolling origins from November 2022 onward, each predicted with a model trained only on data before that origin. Both are honest; the backtest is larger and more realistic.

### Why is R² ≈ 0.99 in the Model Laboratory, yet you say the model has no edge?

Because R² on price levels compares against the mean price. When prices trend, any model that predicts "close to today's price" scores high. The naive baseline achieves R² = 0.997 in the backtest at +1 day while doing no modelling at all. Compare RMSE/MAE against naive instead.

### How long does everything take?

Training: ~7 minutes on CPU. Full walk-forward backtest: ~63 minutes on CPU (most of it Random Forest refits and deep-model refits). Tests: ~1–2 minutes. Dashboard: seconds to first render once artifacts exist.

### Can I forecast a different coin or a different horizon?

Horizons are configurable in `config/models.yaml` (`horizons`) and via the training CLI. A different symbol needs a provider mapping (currently BTC pairs) and cache naming via `BTC_SYMBOL`; treat that as an extension, not a supported switch.

### Can it run on a GPU?

Yes in principle — PyTorch will use CUDA if you install a CUDA build — but the reference results were produced on CPU and `requirements.txt` pins the CPU wheel. Nothing in the code requires a GPU.

### Does the platform place trades?

No. It has no exchange integration, no order placement, no keys and no portfolio logic. It is a research and education tool.

### Where are my trained models and data?

Under `artifacts/` (gitignored runtime data): `artifacts/models/`, `artifacts/cache/`, `artifacts/ledger/predictions.db`, `artifacts/reports/`, `artifacts/logs/`.

## Disclaimer

This software is provided for **research and educational purposes only**. It is **not financial, investment, legal or tax advice**, and nothing in it is a recommendation or solicitation to buy, sell or hold Bitcoin or any other asset. Forecasts are statistical estimates produced by models trained on historical data; they carry wide uncertainty, can be wrong, and **past performance does not predict future results**. Crypto assets are highly volatile and you can lose all of your capital. Always do your own research and consult a licensed professional before making financial decisions. The authors accept no liability for any loss or damage arising from use of this project. Model metrics shown in this repository come from a single reference run and are not a promise of future accuracy.

## License

This project is released under the **[MIT License](LICENSE)** — © 2026 Sidtyagi001.

You are free to use, copy, modify, merge, publish, distribute, sublicense and sell copies of the code and documentation, provided the copyright notice and permission notice are included in all copies or substantial portions. The software is provided "as is", without warranty of any kind.

- **Third-party market data** (Binance, Kraken, Coinbase, CoinGecko) is fetched at runtime from public endpoints and remains subject to each provider's terms; it is not redistributed in this repository.
- **Legacy material** (`data/raw/bitcoin_dataset.csv`, `notebooks/legacy/`) is kept unchanged from the original repository for audit purposes; check its original provenance if you intend to redistribute it separately.

The licence does not change the [disclaimer](#disclaimer): this is research software, not financial advice.
