# Audit Report — Data, Evaluation and Claims

This document is the evidence file for the platform. Every number below was computed from the files in this repository or from the reference runs described in [Reproducibility log](#7-reproducibility-log). Nothing here is estimated or rounded in the project's favour.

- [1. Legacy dataset audit](#1-legacy-dataset-audit)
- [2. Market data and provenance audit](#2-market-data-and-provenance-audit)
- [3. Evaluation protocol audit](#3-evaluation-protocol-audit)
- [4. Reference training run](#4-reference-training-run)
- [5. Walk-forward backtest findings](#5-walk-forward-backtest-findings)
- [6. Prediction ledger status](#6-prediction-ledger-status)
- [7. Reproducibility log](#7-reproducibility-log)
- [8. Known limitations and unresolved items](#8-known-limitations-and-unresolved-items)

---

## 1. Legacy dataset audit

**File:** `data/raw/bitcoin_dataset.csv` (moved unchanged from the repository root).
**SHA-256:** `5fcd3a52e7efb51c486c31d0b56462665d8afc7f91b44b5a30d3bea6e40ee2da` — matches the fingerprint pinned in `data/loader.py`.
**Original notebook:** `notebooks/legacy/bitcoin_price_prediction_exploration.ipynb`, preserved untouched for reference.

### 1.1 Shape and quality

| Check | Result |
|-------|--------|
| Shape | 2,906 rows × 24 columns (`Date` + 23 numeric Bitcoin network/market metrics) |
| Date range | 2010-02-17 → 2018-01-31 (daily, no duplicate dates) |
| Missing cells | 115, spread over 6 columns: `btc_total_bitcoins` (27), `btc_blocks_size` (29), `btc_trade_volume` (21), `btc_difficulty` (16), `btc_median_confirmation_time` (12), `btc_transaction_fees` (10) |
| Zero-price rows | 181 (`btc_market_price == 0`) |
| First non-zero price | 2010-08-17 at $0.0769 |
| Rows priced below $50 | 1,126 |
| Max price | $19,498.68 |

Consequences for modelling: any naive MAPE calculation over the full history divides by zero 181 times; the early history is dominated by sub-$50 prices spanning several orders of magnitude; and the dataset ends in January 2018, so it says nothing about the last eight years of the market.

### 1.2 Target leakage

Correlation with `btc_market_price`:

| Feature | Pearson r with price | Comment |
|---------|---------------------:|---------|
| `btc_market_cap` | **0.99978** | Market cap = price × circulating supply; effectively the target itself. Log–log correlation 0.999227. Daily log-return of price vs daily growth of market cap: **0.9971**. |
| `btc_miners_revenue` | 0.98673 | Contains price × block reward, so it embeds the target as well |
| `btc_estimated_transaction_volume_usd` | 0.96831 | USD-denominated, scales with price |
| `btc_hash_rate` | 0.92088 | Trends with price over 2010–2018 |
| `btc_difficulty` | 0.91694 | Same |
| `btc_trade_volume` | 0.86881 | USD-denominated |

`btc_market_cap` alone is sufficient to "predict" price with near-perfect accuracy without any learning — the classic form of target leakage. Models trained on the original feature set would report meaningless scores.

### 1.3 Collinearity (VIF)

Variance Inflation Factors on standardised predictors (all numeric columns except the target, complete cases n = 2,791):

| Feature | VIF |
|---------|----:|
| `btc_n_transactions_total` | 8,529.1 |
| `btc_blocks_size` | 8,503.8 |
| `btc_market_cap` | 278.2 |
| `btc_miners_revenue` | 263.3 |
| `btc_difficulty` | 238.9 |
| `btc_n_transactions` | 212.5 |
| `btc_hash_rate` | 161.4 |

A reduced "core" predictor set (excluding the cumulative/large aggregates) still reaches VIF 19.1 — usable for linear models but far from independent. This is why the platform does not attempt to salvage the legacy feature set, and why report-style explanations of feature importance from such a set would be uninterpretable.

### 1.4 Decision

The legacy dataset and notebook are **retained for provenance and audit** (visible in the Data Center's *Original repository dataset* panel and in `data/loader.py`), but **no model is trained, validated, tuned or evaluated on them**. All modelling uses validated market data from the platform's own market engine.

---

## 2. Market data and provenance audit

| Item | Finding |
|------|---------|
| Reference data | Binance Spot public REST klines, `BTCUSDT`, daily. **3,418 bars, 2017-08-17 → 2026-12-25**, `has_ohlc = true`, `missing_bars = 0`, no invalid rows dropped at the last refresh. Fetched at `2026-12-26T08:38:32Z`. |
| Proxy label | Binance quotes in USDT; the platform labels the series `BTC/USD` and states in the Data Center, the README and model manifests that BTCUSDT is a USD proxy. USDT peg deviations are not adjusted for. |
| History start | 2017-08-17 — first BTCUSDT daily bar. Pre-2017 cycles are not covered. |
| Failover chain | `binance → kraken → coinbase → coingecko`. CoinGecko is close-only (`has_ohlc = False`); OHLC-dependent indicators are then excluded by the feature pipeline rather than imputed. |
| Validation rules | All OHLC fields present and > 0, `high ≥ low`, deduplicated on timestamp (last wins), sorted, daily timestamps normalised to midnight UTC, in-progress bars dropped, gaps counted and reported. No interpolation or forward-fill. |
| Cache labelling | CSV + JSON sidecar per interval. Freshness: daily 360 min, intraday 15 min. Stale fallback is explicitly labelled `stale` in the UI; if no cache exists and all providers fail, `MarketDataUnavailable` is raised. |
| Intraday cache incident (resolved) | During the first screenshot session an **older build** had written a 1h cache with mis-scaled intraday timestamps (displaying as 1970-01-21). The current provider produced correct 1h bars on re-fetch (999 bars, 2026-11-14 19:00 → 2026-12-26 09:00 UTC, 0 missing), the cache was refreshed, and the Data Center screenshot was re-captured. Daily, 4h and model inputs were unaffected. Intraday caches self-heal after the 15-minute TTL. |
| Live ticker | Spot price is fetched from Binance `/ticker/24hr` and cached separately (`spot_BTCUSD.json`). At the last reference capture: $48,937.64, 24 h −3.09 %. |

---

## 3. Evaluation protocol audit

| Property | Implementation | How it is verified |
|----------|----------------|--------------------|
| Target | Forward log return `log(close[t+h]/close[t])`; price = `close[t] · exp(pred)` | `forecasting/trainer.py`, `tests/test_forecasting.py` |
| Causality of features | Indicators computed with trailing windows only | `tests/test_indicators.py` (truncation invariance: values up to bar `k` are identical when all later bars are removed) |
| No shuffling | Chronological 70 / 15 / 15 split of supervised samples | `tests/test_features.py`, manifest split ranges in `tests/test_forecasting.py` |
| Fold-safe scaling | Imputers/scalers fit on the training fold only | `preprocessing/pipeline.py`, reused inside backtest refits |
| Test split untouched | Test metrics computed once from models trained on train (validation for early stopping / calibration); no hyperparameter search on test | `forecasting/trainer.py` |
| Early stopping & intervals | Neural early stopping uses the tail of the training window; 80 % intervals from held-out residual quantiles | `forecasting/trainer.py`, `models/deep.py` |
| Backtest embargo | For origin `t`, training rows with target after `t` are excluded (`train_end = t − horizon`); scaling every price after an origin must not change predictions up to that origin | `tests/test_backtest.py::test_predictions_do_not_depend_on_data_after_the_origin` |
| Equal treatment of baselines | Naive, drift and log-trend are scored on the same origins as models | `tests/test_backtest.py`, `backtest_comparison.csv` |
| MAPE zero-safeguard | Rows with zero actuals excluded; `None` if none remain | `tests/test_metrics.py` |

Residual risks acknowledged: (a) hyperparameters in `config/models.yaml` were chosen by the developer with general good practice, not tuned on the test split — but no formal nested cross-validation was run; (b) refit cadence (30 / 180 bars) is a compute trade-off; (c) the backtest evaluates forecast error, not trading P&L.

---

## 4. Reference training run

**Run id `20261226-085004`**, manifest `artifacts/models/latest.json`, created `2026-12-26T08:57:08Z`, code version `a8e1bb1` (repository HEAD at training time), 24 artifacts (8 models × 3 horizons).

- Data: 3,418 daily bars, 2017-08-17 → 2026-12-25, provider binance, status `cached`, 30 features, `has_ohlc = true`, `missing_bars = 0`.
- Supervised samples per horizon (h = 1): train 2,349 (origins 2017-10-16 → 2024-03-22), validation 503 (→ 2025-08-07), test 505 (→ 2026-12-25).
- Wall-clock: started 14:20:05, finished 14:27:08 local time on the reference machine (≈ 7 minutes, CPU only).
- Latest h = 1 forecast (Linear Regression): origin 2026-12-25, close $49,907.12, predicted $50,036.25 (+0.26 %), target 2026-12-26.

Held-out test metrics (all 24 artifacts) are reproduced in the README's [Results](../README.md#results-reference-run) section and in `artifacts/reports/metrics_summary.csv`. Summary for h = 1:

| Model | Test RMSE | Test MAPE | Dir. acc. | Train RMSE | Gap (test / train) |
|-------|----------:|----------:|----------:|-----------:|-------------------:|
| Random Forest | 1,865.8 | 1.70 % | 51.1 % | 926.0 | 2.0× |
| LSTM | 1,882.1 | 1.70 % | 47.3 % | 1,002.7 | 1.9× |
| GRU | 1,888.2 | 1.71 % | 47.9 % | 1,003.3 | 1.9× |
| Linear Regression | 1,901.5 | 1.75 % | 50.7 % | 1,002.6 | 1.9× |
| N-BEATS | 1,905.7 | 1.74 % | 47.9 % | 958.0 | 2.0× |
| XGBoost | 1,993.4 | 1.80 % | 49.7 % | 682.1 | 2.9× |
| LightGBM | 2,027.3 | 1.85 % | 50.1 % | 609.2 | 3.3× |
| SVR | 2,091.8 | 1.91 % | 50.3 % | 712.4 | 2.9× |

Source: `artifacts/reports/metrics_summary.csv` (72 rows = 24 artifacts × 3 splits). The train/test RMSE gap of 1.9–3.3× is itself a warning: the models fit in-sample structure that only partly carries over, which the backtest then confirms. Note that XGBoost, LightGBM and SVR have the *lowest* train RMSE and the *highest* gap — the most in-sample overfit — and they are also the three weakest models in the +1-day walk-forward backtest.

**R² caveat.** Test-split R² on price levels is 0.988–0.990 at +1 day and falls to 0.56 for the best model at +30 days. Price-level R² is dominated by autocorrelation: in the backtest the *naive* baseline reaches R² = 0.9968 at +1 day, 0.9783 at +7 days and 0.8893 at +30 days without fitting anything. R² is reported for completeness, not as evidence of skill.

---

## 5. Walk-forward backtest findings

**Run:** `python -m evaluation.run_backtests --horizons 1 7 30 --models all`, report `artifacts/reports/backtest_summary.json`, `created_at 2026-12-26T10:24:27Z`, wall-clock **3,777.5 s (63.0 min)**, 33 series (8 models + 3 baselines × 3 horizons), data 3,418 daily bars through 2026-12-25, 0 failed series.

| Horizon | Origins | Best model (RMSE) | Naive baseline RMSE | Best model vs naive | Who wins on RMSE | Directional accuracy range |
|--------:|--------:|-------------------|--------------------:|--------------------:|------------------|---------------------------:|
| +1 day | 1,511 | Random Forest 1,667.9 | 1,665.9 | **+0.1 % worse** | Naive / Drift | 48.8 % – 51.0 % |
| +7 days | 1,508 | N-BEATS 4,309.6 | 4,314.4 | **−0.1 % better** (worse MAE) | N-BEATS (marginally) | 49.8 % – 52.9 % |
| +30 days | 1,498 | N-BEATS 9,909.6 | 9,675.7 | **+2.4 % worse** | Naive | 43.7 % – 56.1 % (naive 56.1 %) |

Full per-series tables are in the README. Key findings:

1. **The naive random-walk baseline is the strongest or statistically tied-strongest forecaster at every horizon.** No model delivers a meaningful RMSE, MAE or MAPE improvement.
2. **Deep sequence models (N-BEATS, GRU, LSTM) are the best-performing models** at +7 and +30 days, beating the other five model families consistently, though not the naive baseline by a meaningful margin.
3. **Tree ensembles degrade most at long horizons** (Random Forest, XGBoost, LightGBM sit at the bottom at +30 days, with RMSE 12,453–14,070 vs naive 9,676).
4. **Directional accuracy is coin-flip territory** for every model at +1 and +7 days. At +30 days the naive "price is up vs 30 days ago" direction was right 56.1 % of the time over this sample; no model matched it.
5. **The log-linear trend baseline fails catastrophically** (RMSE ~27,000–28,300; MAPE 41–43 %), a reminder that extrapolating a multi-year uptrend through a drawdown is not a viable baseline for this data.
6. **R² in the backtest is ~0.997 for both naive and the best models at +1 day**, which is why the platform headlines RMSE-vs-naive rather than R².

**Conclusion for users.** On daily BTC/USD data with these features, models and CPU-scale architectures, there is **no demonstrated exploitable edge over "predict no change"**. The platform's contribution is a rigorous, reproducible and accountable way to reach and monitor that conclusion — not a profitable forecasting signal. Anyone using the forecasts should treat them as scenario estimates with intervals, and should expect the ledger to confirm the backtest's message over time.

---

## 6. Prediction ledger status

| Item | State at delivery |
|------|-------------------|
| Database | `artifacts/ledger/predictions.db` (SQLite, append-only semantics enforced by code and hash chain) |
| Records | 24 — all 8 models × horizons +1, +7, +30 from the 2026-12-25 close |
| Pending | 24 (target dates 2026-12-26, 2027-01-01, 2027-01-24 are in the future) |
| Resolved | **0** — no outcomes exist yet; nothing was fabricated |
| Hash chain | Verified intact (`tracker.verify_chain()` → ok) |
| Resolution rule | Only a pending record can be resolved, using the validated close on its target date (or, if that daily bar is missing, the first available bar after it, recorded in `actual_date`; no interpolation). Only outcome columns are updated; forecast fields and hashes are immutable. Records with no bar yet stay pending as `waiting_for_data` |

Resolved-sample metrics (MAE, MAPE, directional accuracy) are therefore displayed as `n/a`. The automated tests exercise resolution, idempotent recording and tamper detection on synthetic data (`tests/test_tracker.py`, 14 tests).

---

## 7. Reproducibility log

Reference environment: Windows, Python 3.11.16 in `repo/.venv`, CPU-only. Versions: numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, xgboost 3.2.0, lightgbm 4.7.0, torch 2.16.0+cpu, streamlit 1.69.0, plotly 7.3.0, pytest 9.2.0, playwright 1.66.1. Repository HEAD at the time of the runs: `a8e1bb1`.

| Step | Command | Result |
|------|---------|--------|
| Tests (first full run) | `python -m pytest -q` (from `repo/`) | **130 passed in 67.06 s** |
| Tests (final verification run, after all fixes and docs) | `python -m pytest -q -p no:cacheprovider` | **130 passed in 35.25 s** |
| Training | `python -m forecasting.train --refresh-data` (all models, all horizons) | Run `20261226-085004`, 24 artifacts, ~7 min, manifest + `metrics_summary.csv` written |
| Backtest | `python -m evaluation.run_backtests --horizons 1 7 30 --models all` | 33 series, 3,777.5 s, report `created_at 2026-12-26T10:24:27Z`, 4 report files written |
| Ledger seed | `forecasting.tracker.record_forecast` for each artifact's latest forecast from the manifest | 24 pending records, chain intact |
| Dashboard | `python -m streamlit run app.py --server.port 8502 --server.headless true` | health `200 ok` |
| Screenshots | `python scripts/capture_screenshots.py --url http://localhost:8502 --out docs/images` | 9 PNGs re-captured after the backtest and ledger seed (74 s) |

Artifacts produced (all gitignored runtime data, regenerable):

- `artifacts/reports/metrics_summary.csv` — 72 rows (24 artifacts × 3 splits).
- `artifacts/reports/backtest_summary.json`, `backtest_comparison.csv` (33 rows), `backtest_predictions_h1.csv` (1,511 origins × 11 series), `backtest_predictions_h7.csv`, `backtest_predictions_h30.csv`.
- `artifacts/models/latest.json`, `artifacts/models/20261226-085004/` (24 model files + manifest).
- `artifacts/ledger/predictions.db` (24 records).

Not done in the 2026-12-26 build environment: pushing to GitHub and creating a LICENSE. Both were completed on 2026-12-27 — see section 9.

---

## 8. Known limitations and unresolved items

1. **No predictive edge demonstrated** — see section 5. This is a finding, not a bug to be patched by tuning on the test set.
2. **Proxy asset** — BTCUSDT treated as BTC/USD; USDT basis risk and non-Binance history before 2017-08-17 are not covered.
3. **Small neural architectures** — chosen so that full training and walk-forward refits finish on CPU. Larger architectures, richer features (order-book, on-chain, macro) or regime features are legitimate research directions but would need a fresh, fully reported evaluation.
4. **Refit cadence approximation** — tabular models refit every 30 bars and deep models every 180 during backtests; a stricter daily refit would be more expensive.
5. **No trading-cost / strategy evaluation** — direction accuracy and price error are measured; profitability is deliberately not claimed.
6. **Tracker sample is zero-resolved** until after 2026-12-26 and grows slowly (3 horizons; +30d targets take a month). Ledger statistics will be noisy for months.
7. **Licence** — resolved 2026-12-27: the repository is MIT-licensed (`LICENSE`, © 2026 Sidtyagi001); third-party market data is not covered by that licence.
8. **Screenshot capture** — uses Playwright with a locally installed browser (`msedge` channel by default, Chromium as fallback); the exact fonts/rendering can differ slightly across machines.
9. **Push** — resolved 2026-12-27: the rebuilt repository was pushed to GitHub (`main`), and the GitHub About description and topics were set.

---

## 9. Post-delivery log (2026-12-27)

| Item | Result |
|------|--------|
| Published to GitHub | `main` pushed to `https://github.com/Sidtyagi001/Bitcoin-Price-Prediction` — three commits on top of the original `a8e1bb1` (platform rebuild; README AEO + docs update; `.gitattributes`), authored under the repository owner's GitHub identity |
| Live verification | Public page rendered in headless Brave 159: all 17 README images loaded, 19 tables rendered, the Mermaid architecture diagram rendered, commit history linked to the owner's account, language bar `Python 50.7 % · Jupyter Notebook 49.3 %` after `.gitattributes` |
| Licence | `LICENSE` added — MIT License, © 2026 Sidtyagi001. README badge, License section, FAQ and At-a-glance row, `llms.txt`, `CONTRIBUTING.md`, `docs/SEO.md`, `docs/structured-data.json` and this file updated accordingly |
| GitHub About | Description and the 20 topics from `docs/SEO.md` §2 set through the GitHub REST API with the owner's stored credential; the social preview image still has to be uploaded manually in Settings |
| Docs additions | README "At a glance" table and question-shaped FAQ headings; `docs/SEO.md` extended for SEO / AEO / AIO; `docs/structured-data.json`; `docs/images/social-preview.png` (1280×640) |
