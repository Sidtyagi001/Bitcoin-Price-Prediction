# SEO, AEO and AIO Notes

This file records how the repository is described to search engines, GitHub search, answer engines and AI assistants — using **only claims the project can back up**. Honest positioning ranks better long-term than "100 % accurate Bitcoin prediction" clickbait, which the project explicitly avoids.

It covers three overlapping disciplines:

- **SEO** — being found and ranked: titles, descriptions, topics, keywords, links, structured headings.
- **AEO (Answer Engine Optimization)** — being chosen as the direct answer: question-shaped headings, a crisp first-sentence answer, extractable facts and tables.
- **AIO (AI Overview / AI assistant optimization)** — being quoted *correctly* by ChatGPT, Perplexity, Gemini, Copilot and Google AI Overviews: self-contained answers, consistent numbers across files, machine-readable summaries (`llms.txt`, JSON-LD) and explicit caveats so a summary never overstates the project.

## 1. Positioning

**One line:** A public research platform that forecasts Bitcoin at +1, +7 and +30 days with eight machine-learning models, evaluates them leak-free against naive baselines, and tracks every forecast in a tamper-evident ledger.

**What makes it findable and different**

- Named models developers search for together: Linear Regression, Random Forest, XGBoost, LightGBM, SVR, LSTM, GRU, N-BEATS.
- A real evaluation story: chronological splits, walk-forward backtesting, embargo, naive/drift/trend baselines, honest negative result.
- A real interface: Streamlit + Plotly dark terminal with seven sections, screenshots in the README.
- An unusual accountability feature: append-only, SHA-256 hash-chained forecast ledger scored against actual outcomes.
- Ready-to-run: no API keys, CPU-only, 130 tests, one-command training and backtesting.

## 2. GitHub repository settings

**Status (2026-12-27):** the About description and the 20 topics below are applied to the repository. The social preview image still has to be uploaded in Settings (it is not settable through git or the REST API used for the About box).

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

**Social preview image:** upload [`docs/images/social-preview.png`](images/social-preview.png) (1280×640 PNG, rendered from `docs/images/banner.svg`). `docs/images/hero.png` also works. The image is applied in repository settings, not by git.

**Features:** enable *Issues* (bug reports and feature requests are welcome; the templates are optional), keep *Discussions* optional. Do not enable *Sponsors* or donation claims unless the owner sets them up.

## 3. README search surface

The README is the main landing page. Its structure is intentionally scannable:

- **H1** contains the primary phrase: *Bitcoin AI — Price Prediction & Market Intelligence Platform*.
- **First paragraph** defines the project in plain words and repeats the core keywords naturally (Bitcoin, forecasts, +1/+7/+30 days, eight machine-learning models, walk-forward, ledger, Streamlit).
- The **"What the evidence says"** blockquote contains the honest finding and key phrases people actually search for ("walk-forward", "naive baseline", "directional accuracy") — and sets accurate expectations before any screenshot.
- **H2 sections** map to distinct query intents: At a glance, Why this project exists, Features, Screenshots, Architecture, Market data and provenance, Features and the no-leakage protocol, Models, Results, Quick start, Dashboard guide, Configuration, Project structure, Testing, Documentation, Limitations, FAQ, Disclaimer, License.
- **Real numbers** (RMSE, MAE, MAPE, directional accuracy) and results tables satisfy "numbers or it didn't happen" evaluation by readers and ranking systems alike.
- **Image alt text** describes each screenshot's content (e.g. "Backtesting Laboratory — walk-forward results vs naive baselines, with drill-downs"). File names are descriptive: `hero.png`, `dashboard-overview.png`, `market-analysis.png`, `prediction-center.png`, `model-comparison.png`, `backtesting.png`, `technical-indicators.png`, `data-center.png`, `prediction-tracker.png`, `banner.svg`, `social-preview.png`.
- **Table of contents anchors** make deep sections linkable from issues, Reddit/HN posts and docs.

## 4. AEO and AIO — being the answer, and being quoted correctly

### 4.1 What the README does for answer engines and AI assistants

| Technique | Where in `README.md` | Why it helps |
|---|---|---|
| Definition in the opening paragraph | under the H1, before anything else | Answer engines and AI Overviews lift a concise "X is …" definition |
| "What the evidence says" blockquote before any screenshot | intro | the single most quotable claim (the honest result) cannot be missed or paraphrased as "beats the market" |
| Quick-answer table | `## At a glance` | eight high-intent questions answered in one table cell each, each linking to the full section |
| Question-shaped `###` headings with a self-contained first sentence | `## FAQ` (18 questions) | headings match real queries ("how accurate", "how do I install", "is it free", "do I need an API key"); every answer still makes sense when extracted alone |
| Numbers with units and context | Results tables | extractable facts (e.g. naive RMSE 1,665.9 USD at +1 day) instead of vague claims |
| Stable deep links | `#at-a-glance`, `#quick-start`, `#results-reference-run`, `#faq`, `#license` … | assistants and posts can cite the exact section |
| Explicit negative answers | FAQ, Limitations, Disclaimer | "no model meaningfully beats naive", "not financial advice", "no trading integration" — they stop wrong summaries |
| Same facts across files | README ↔ `llms.txt` ↔ `docs/AUDIT.md` ↔ `docs/structured-data.json` ↔ `CHANGELOG.md` | an assistant that reads two sources gets the same numbers |

### 4.2 Canonical answers (use these exact facts)

| Question | Canonical answer | Source |
|---|---|---|
| What is Bitcoin AI? | A CPU-only Python research platform and Streamlit dashboard that forecasts Bitcoin at +1, +7 and +30 days with eight machine-learning models, evaluates them leak-free against naive baselines, and records every published forecast in an append-only, SHA-256 hash-chained ledger. | README intro · `llms.txt` |
| Can machine learning predict Bitcoin's price? | Not in any economically meaningful way in this project's walk-forward backtest (1,498–1,511 daily origins, November 2022 → December 2026): no model meaningfully beat the naive baseline, and directional accuracy is 43–56 %. | README Results · `docs/AUDIT.md` |
| Which models are included? | Linear Regression, Random Forest, XGBoost, LightGBM, Support Vector Regression, LSTM, GRU and N-BEATS — 24 trained artifacts per run (+1, +7, +30 days). | README Models |
| What data is used? | Binance Spot public klines, BTCUSDT used as a BTC/USD proxy from 2017-08-17 (3,418 daily bars to 2026-12-25), with Kraken → Coinbase → CoinGecko failover; no API keys required. | README Market data |
| How do I run it? | Python 3.11: `pip install -r requirements.txt`, `python -m forecasting.train --refresh-data` (~7 min on CPU), `python -m streamlit run app.py`. | README Quick start · `docs/USAGE.md` |
| Is it free, and what licence applies? | Free to run locally — no paid services, accounts or keys. Code and documentation are released under the MIT License (© 2026 Sidtyagi001); third-party market data fetched at runtime stays subject to its providers' terms. | README License · `LICENSE` |
| What is in the ledger at delivery? | 24 pending forecasts (8 models × 3 horizons from the 2026-12-25 close; targets 2026-12-26, 2027-01-01, 2027-01-24), 0 resolved, hash chain intact. | README Results · `docs/AUDIT.md` |
| Is it financial advice? | No. It is a research and education tool; forecasts carry wide uncertainty and past performance does not predict future results. | README Disclaimer |

### 4.3 Structured data (JSON-LD) for a future hosted page

- [`docs/structured-data.json`](structured-data.json) contains a `SoftwareSourceCode` + `FAQPage` JSON-LD graph whose answers are copied from the README.
- GitHub strips `<script>` tags from README files, so JSON-LD cannot be embedded there. When the project gets a hosted landing page (GitHub Pages, Streamlit Community Cloud, a docs site), paste the file inside `<script type="application/ld+json"> … </script>` in the page `<head>`, or serve it from `/structured-data.json`.
- Do **not** add `aggregateRating`, review counts or download counts — there are none, and inventing them breaks both search guidelines and the project's honesty rules.
- Re-validate the file with a Schema Markup Validator or Google's Rich Results Test after any edit.

### 4.4 Keeping AI summaries accurate

- When a new reference run changes numbers, update **all** of: `README.md` (Results, and At a glance if a headline changes), `llms.txt`, `docs/AUDIT.md` (reproducibility log), `docs/structured-data.json`, `CHANGELOG.md`.
- `llms.txt` is the compact canonical brief for agents; keep its "Honest headline result" and "Caveats" sections in sync with the README.
- Prefer exact phrases such as "no model meaningfully beats the naive baseline" over hedges like "may not always outperform" — the former survives summarisation, the latter turns into "outperforms".
- GitHub blocks most AI crawlers on `github.com`, so crawler access is not something the repository can change. What the repository controls is what is in it: clean Markdown, `llms.txt`, question-shaped FAQ headings, and consistent, checkable numbers — repositories are surfaced anyway through search indexes, mirrors and code corpora.

## 5. Keyword groups (content already matches these intents)

| Intent | Queries | Where satisfied |
|--------|---------|-----------------|
| Learn / how-to | bitcoin price prediction machine learning python; lstm vs gru vs n-beats bitcoin; streamlit crypto dashboard; xgboost bitcoin forecasting | README models/results, `docs/PROJECT_GUIDE.md`, `docs/USAGE.md` |
| Methodology | walk-forward backtest bitcoin; avoid data leakage time series; embargo backtest; naive baseline forecasting | README evaluation protocol, `docs/AUDIT.md`, tests |
| Data | binance klines python OHLCV cache; coingecko fallback OHLC; validate OHLCV data quality | README market data, `docs/PROJECT_GUIDE.md`, Data Center screenshot |
| Accountability | prediction tracking ledger; hash chain audit trail; forecast vs actual log | README tracker sections, `docs/PROJECT_GUIDE.md`, `prediction-tracker.png` |
| Evaluation of the claim | can machine learning predict bitcoin; is bitcoin predictable | README "What the evidence says", backtest tables, `docs/AUDIT.md` |

Long-tail, low-competition phrases the repo genuinely answers: *"bitcoin forecasting walk-forward validation naive baseline"*, *"leak-free LSTM GRU N-BEATS comparison"*, *"streamlit bitcoin terminal plotly dark"*, *"append-only prediction ledger hash chain"*, *"legacy bitcoin_dataset.csv btc_market_cap leakage"*.

## 6. Titles and descriptions for external posts

**Title options**

- Show HN / r/MachineLearning style: *"I rebuilt a leaked Bitcoin-price notebook into a leak-free, 8-model forecasting platform — and the honest result is that nothing beats 'predict no change'"*
- Dev.to / Medium: *"Bitcoin price prediction with 8 ML models: walk-forward evaluation, naive baselines, and a forecast ledger"*
- LinkedIn / X: *"Bitcoin AI: a research terminal that keeps score — 8 models, leak-free backtests, tamper-evident ledger"*

**Meta description** (≈ 155 characters):

```text
Open Bitcoin forecasting platform: 8 ML models for +1/+7/+30 days, leak-free walk-forward backtests vs naive baselines, Streamlit terminal and a hash-chained forecast ledger.
```

**Rules for any announcement:** quote only numbers from `README.md`/`docs/AUDIT.md`, lead with the honest finding, never promise accuracy or profit, always add "not financial advice".

## 7. Machine-readable and structured signals

- **`llms.txt`** at the repository root gives AI agents a compact, accurate summary with canonical links and explicit caveats.
- **`docs/structured-data.json`** — JSON-LD (`SoftwareSourceCode` + `FAQPage`) for a hosted landing page.
- **`LICENSE`** — MIT; permissive licensing lets GitHub, search indexes and package mirrors classify and reuse the repository without ambiguity.
- **`docs/AUDIT.md`** provides the evidence trail that reviewers, journalists and ranking systems look for (dataset fingerprints, leakage analysis, reproducibility log).
- **`CHANGELOG.md`** documents the evolution (legacy notebook → platform), which helps with "what's new" freshness signals.
- **Test results and versions** are stated precisely (130 tests passing, Python 3.11, Streamlit 1.69) so nothing is stale or exaggerated.

## 8. Off-repo checklist for the owner

1. About description and topics are set (done 2026-12-27); update them here and in repository settings if the positioning changes.
2. Upload `docs/images/social-preview.png` as the social preview image (Settings → General → Social preview) — not settable by git or the REST API.
3. License is **MIT** (`LICENSE`, © 2026 Sidtyagi001) and detected by GitHub; keep the copyright line current.
4. Keep `main` clean: make sure `artifacts/` and `.env` are not committed, and keep `docs/images/*.png` committed.
5. Verify the README renders on GitHub (banner, badges, Mermaid diagram, screenshot tables, FAQ anchors).
6. If you deploy a hosted demo, add its URL to the About website field and to the README Quick start, and embed `docs/structured-data.json` in its `<head>`; never link to localhost.
7. Avoid keyword stuffing, fake "100 % accuracy" claims, or paid backlink schemes — they contradict the project's premise and its audit file.

## 9. What not to claim

- ❌ "Accurate Bitcoin price prediction", "profitable signals", "win rate 90 %", "guaranteed returns".
- ❌ Test-split R² (0.99) presented as skill — it is a price-level artefact explained in the README and AUDIT.
- ❌ "Real-time predictions" — forecasts are generated on request from the latest complete daily bar.
- ❌ Any badge or metric that is not re-runnable from the repository.
