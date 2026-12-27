# SEO and Discoverability Notes

This file records how the repository is described to search engines, GitHub search and AI agents — using **only claims the project can back up**. Honest positioning ranks better long-term than "100 % accurate Bitcoin prediction" clickbait, which the project explicitly avoids.

## 1. Positioning

**One line:** An open research platform that forecasts Bitcoin at +1, +7 and +30 days with eight machine-learning models, evaluates them leak-free against naive baselines, and tracks every forecast in a tamper-evident ledger.

**What makes it findable and different**

- Named models developers search for together: Linear Regression, Random Forest, XGBoost, LightGBM, SVR, LSTM, GRU, N-BEATS.
- A real evaluation story: chronological splits, walk-forward backtesting, embargo, naive/drift/trend baselines, honest negative result.
- A real interface: Streamlit + Plotly dark terminal with seven sections, screenshots in the README.
- An unusual accountability feature: append-only, SHA-256 hash-chained forecast ledger scored against actual outcomes.
- Ready-to-run: no API keys, CPU-only, 130 tests, one-command training and backtesting.

## 2. GitHub repository settings (owner action)

**About → Description** (≤ 160 characters, fits GitHub's field):

```text
Bitcoin price prediction research platform: 8 ML models (+1/+7/+30d), leak-free walk-forward backtests, and a tamper-evident forecast tracker.
```

**Website:** leave empty until a hosted demo exists; do not point at a localhost URL.

**Topics** (GitHub allows up to 20; paste as space- or comma-separated):

```text
bitcoin, cryptocurrency, price-prediction, machine-learning, deep-learning, time-series, forecasting, lstm, gru, n-beats, xgboost, lightgbm, random-forest, svr, scikit-learn, pytorch, streamlit, plotly, backtesting, walk-forward-validation
```

Optional alternates if you drop any of the above: `financial-forecasting`, `quantitative-finance`, `model-evaluation`, `data-science`, `python`.

**Social preview image:** upload `docs/images/banner.svg` (GitHub accepts PNG/JPG for social preview; export the SVG to a 1280×640 PNG if the upload rejects SVG). `docs/images/hero.png` also works as an alternative.

**Features:** enable *Issues* (bug reports and feature requests are welcome; the templates are optional), keep *Discussions* optional. Do not enable *Sponsors* or donation claims unless the owner sets them up.

## 3. README search surface

The README is the main landing page. Its structure is intentionally scannable:

- **H1** contains the primary phrase: *Bitcoin AI — Price Prediction & Market Intelligence Platform*.
- **First paragraph** repeats the core keywords naturally (Bitcoin, forecasts, +1/+7/+30 days, eight machine-learning models, walk-forward, ledger, Streamlit).
- The **"What the evidence says"** blockquote contains the honest finding and key phrases people actually search for ("walk-forward", "naive baseline", "directional accuracy") — and sets accurate expectations before any screenshot.
- **H2 sections** map to distinct query intents: Features, Screenshots, Architecture, Market data and provenance, Features and the no-leakage protocol, Models, Results, Quick start, Dashboard guide, Configuration, Project structure, Testing, Limitations, FAQ, Disclaimer, License.
- **Real numbers** (RMSE, MAE, MAPE, directional accuracy) and a results table satisfy "numbers or it didn't happen" evaluation by readers and ranking systems alike.
- **Image alt text** describes each screenshot's content (e.g. "Backtesting Laboratory — walk-forward results vs naive baselines, with drill-downs"). File names are descriptive: `hero.png`, `dashboard-overview.png`, `market-analysis.png`, `prediction-center.png`, `model-comparison.png`, `backtesting.png`, `technical-indicators.png`, `data-center.png`, `prediction-tracker.png`, `banner.svg`.
- **Table of contents anchors** make deep sections linkable from issues, Reddit/HN posts and docs.

## 4. Keyword groups (content already matches these intents)

| Intent | Queries | Where satisfied |
|--------|---------|-----------------|
| Learn / how-to | bitcoin price prediction machine learning python; lstm vs gru vs n-beats bitcoin; streamlit crypto dashboard; xgboost bitcoin forecasting | README models/results, `docs/PROJECT_GUIDE.md`, `docs/USAGE.md` |
| Methodology | walk-forward backtest bitcoin; avoid data leakage time series; embargo backtest; naive baseline forecasting | README evaluation protocol, `docs/AUDIT.md`, tests |
| Data | binance klines python OHLCV cache; coingecko fallback OHLC; validate OHLCV data quality | README market data, `docs/PROJECT_GUIDE.md`, Data Center screenshot |
| Accountability | prediction tracking ledger; hash chain audit trail; forecast vs actual log | README tracker sections, `docs/PROJECT_GUIDE.md`, `prediction-tracker.png` |
| Evaluation of the claim | can machine learning predict bitcoin; is bitcoin predictable | README "What the evidence says", backtest tables, `docs/AUDIT.md` |

Long-tail, low-competition phrases the repo genuinely answers: *"bitcoin forecasting walk-forward validation naive baseline"*, *"leak-free LSTM GRU N-BEATS comparison"*, *"streamlit bitcoin terminal plotly dark"*, *"append-only prediction ledger hash chain"*, *"legacy bitcoin_dataset.csv btc_market_cap leakage"*.

## 5. Titles and descriptions for external posts

**Title options**

- Show HN / r/MachineLearning style: *"I rebuilt a leaked Bitcoin-price notebook into a leak-free, 8-model forecasting platform — and the honest result is that nothing beats 'predict no change'"*
- Dev.to / Medium: *"Bitcoin price prediction with 8 ML models: walk-forward evaluation, naive baselines, and a forecast ledger"*
- LinkedIn / X: *"Bitcoin AI: a research terminal that keeps score — 8 models, leak-free backtests, tamper-evident ledger"*

**Meta description** (≈ 155 characters):

```text
Open Bitcoin forecasting platform: 8 ML models for +1/+7/+30 days, leak-free walk-forward backtests vs naive baselines, Streamlit terminal and a hash-chained forecast ledger.
```

**Rules for any announcement:** quote only numbers from `README.md`/`docs/AUDIT.md`, lead with the honest finding, never promise accuracy or profit, always add "not financial advice".

## 6. Machine-readable and structured signals

- **`llms.txt`** at the repository root gives AI agents a compact, accurate summary with canonical links and explicit caveats.
- **`docs/AUDIT.md`** provides the evidence trail that reviewers, journalists and ranking systems look for (dataset fingerprints, leakage analysis, reproducibility log).
- **`CHANGELOG.md`** documents the evolution (legacy notebook → platform), which helps with "what's new" freshness signals.
- **Test results and versions** are stated precisely (130 tests passing, Python 3.11, Streamlit 1.69) so nothing is stale or exaggerated.

## 7. Off-repo checklist for the owner

1. Set the About description and topics above in GitHub repository settings.
2. Upload a social preview image (export `docs/images/banner.svg` to PNG at 1280×640).
3. Confirm the repository license (currently **not chosen**) — search engines and companies treat unlicensed repositories as "all rights reserved", which limits discovery and reuse.
4. Keep `main` clean: push the local commit(s), make sure `artifacts/` and `.env` are not committed, and keep `docs/images/*.png` committed.
5. After pushing, verify the README renders (banner, badges, Mermaid diagram, screenshot tables) on GitHub.
6. If you deploy a hosted demo, add its URL to the About website field and to the README Quick start; never link to localhost.
7. Avoid keyword stuffing, fake "100 % accuracy" claims, or paid backlink schemes — they contradict the project's premise and its audit file.

## 8. What not to claim

- ❌ "Accurate Bitcoin price prediction", "profitable signals", "win rate 90 %", "guaranteed returns".
- ❌ Test-split R² (0.99) presented as skill — it is a price-level artefact explained in the README and AUDIT.
- ❌ "Real-time predictions" — forecasts are generated on request from the latest complete daily bar.
- ❌ Any badge or metric that is not re-runnable from the repository.
