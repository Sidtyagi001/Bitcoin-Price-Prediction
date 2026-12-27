# Contributing to Bitcoin AI — Price Prediction & Market Intelligence Platform

Thanks for taking the time to improve this project. It is a research and education codebase, and contributions are judged by one rule first: **every number shown to a user must be reproducible and honestly labelled.**

## Ground rules

1. **No fabricated data, results or screenshots.** Never commit invented metrics, hand-edited prediction CSVs, synthetic "live" prices or doctored images. If you change a model or feature, re-run training/backtests and paste the real output.
2. **No leakage.** Any new feature must be computable from bars at or before the origin bar `t`. Labels are future log returns; never let a transform see the future. Scaling and imputation are fit inside each training fold only.
3. **Chronological evaluation only.** No shuffling of time series, no random train/test splits, no tuning on the test split.
4. **The ledger is append-only.** `forecasting/tracker.py` records are immutable once written. Every write extends a SHA-256 hash chain; never rewrite history to "fix" a bad forecast.
5. **Secrets never enter the repo.** Market data needs no API key. Put any optional key in `.env` (gitignored) and reference it through `config/settings.py`.
6. **Be honest in UI copy.** No guaranteed-profit, "accurate prediction" or win-rate claims. Forecasts are statistical estimates with intervals, not advice.

## Development setup

```bash
git clone https://github.com/Sidtyagi001/Bitcoin-Price-Prediction.git
cd Bitcoin-Price-Prediction

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements-dev.txt      # runtime deps + pytest + Playwright (screenshots)
python -m playwright install chromium    # only needed to re-capture docs screenshots
```

Python 3.11 is the tested interpreter (3.10+ should work).

## Project layout (where things go)

| Area | Location | Notes |
|------|----------|-------|
| Configuration | `config/` | `settings.py` (env + paths), `models.yaml` (model params, splits, features), `registry.py` |
| Market data | `market/` | provider adapters (`providers.py`), failover + validation + cache (`engine.py`) |
| Features | `features/` | causal indicators (`indicators.py`) and the feature matrix (`builder.py`) |
| Preprocessing | `preprocessing/` | fold-safe scaling and `chronological_split` |
| Models | `models/` | sklearn/XGB/LGBM/SVR wrappers (`tabular.py`), torch sequence models (`deep.py`), factory (`registry.py`) |
| Training & inference | `forecasting/` | `trainer.py`, `predictor.py`, `tracker.py` (ledger), CLI `train.py` |
| Evaluation | `evaluation/` | `metrics.py`, walk-forward `backtest.py`, CLI `run_backtests.py` |
| Dashboard | `app.py`, `dashboard/`, `services/`, `visualization/` | Streamlit views, chart builders, cached service layer |
| Tests | `tests/` | `pytest`; synthetic data only, no network required |
| Docs | `docs/`, `README.md`, `llms.txt` | screenshots live in `docs/images/` |

Guidelines:

- Keep I/O and UI out of models and metrics. `evaluation/metrics.py`, `evaluation/backtest.py` and `features/` must stay pure-pandas/numpy.
- New indicators go in `features/indicators.py`, are registered in `build_features`, and need a causality test in `tests/test_indicators.py`.
- New models implement the `BaseForecaster` interface in `models/base.py`, register in `models/registry.py` and get an entry in `config/models.yaml`. Save/load round-trips must be covered in `tests/test_models.py`.
- Chart code belongs in `visualization/charts.py`; view files in `dashboard/views/` only arrange layout and widgets.

## Running checks locally

```bash
# full test suite (about 1–2 minutes on CPU, 130 tests)
python -m pytest -q

# quick subset
python -m pytest tests/test_metrics.py tests/test_indicators.py tests/test_features.py -q

# retrain all 24 artifacts (8 models × 3 horizons) and rebuild the manifest
python -m forecasting.train --refresh-data

# walk-forward backtest (all models, all horizons — runs long on CPU)
python -m evaluation.run_backtests
python -m evaluation.run_backtests --horizons 1 --models linear_regression random_forest
python -m evaluation.run_backtests --horizons 1 --baselines-only

# dashboard
python -m streamlit run app.py

# refresh documentation screenshots (dashboard must be running)
python scripts/capture_screenshots.py --url http://localhost:8501 --out docs/images
```

Before opening a pull request:

- [ ] `python -m pytest -q` passes.
- [ ] Training still produces a complete manifest (`artifacts/models/latest.json`) when you touched features, models or splits.
- [ ] Any changed number in `README.md` or `docs/` comes from a run on `main` you can reproduce and describe in the PR.
- [ ] No `.env`, API keys, model binaries, caches or ledgers are staged (`artifacts/` runtime folders are gitignored).
- [ ] Docs updated when behaviour or the UI changes.

## Pull requests

- Branch from `main`; keep PRs focused and describe **what changed and how you verified it** (commands + observed output, not "should work").
- Include the real before/after test output if you touched evaluation code.
- If you update a screenshot, capture it from the running app with `scripts/capture_screenshots.py`; do not Photoshop numbers.
- Commits: short imperative subject, body explaining the "why" when non-obvious.

## Reporting bugs and proposing features

Open an issue with:

- what you ran (command + environment: OS, Python version, CPU/GPU),
- what you expected vs what happened (full traceback or log excerpt is ideal),
- for data issues: provider, symbol, date and the validation report shown in the Data Center.

Feature requests are welcome when they fit the mission (rigorous, explainable BTC market intelligence). Please state how the proposal avoids leakage and how it would be evaluated.

## Data ethics and finance disclaimer

This project must never be presented as financial advice or as a trading system with expected profits. Contributions that add "buy/sell signals" should frame them as research indicators with documented limitations, never as recommendations.

By contributing you agree that your work is licensed under the same terms as the rest of the repository (see the note on licensing in the README — a licence has not been chosen yet) and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
