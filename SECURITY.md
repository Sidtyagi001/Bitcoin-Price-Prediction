# Security Policy

## Supported versions

This repository is developed on the `main` branch only. Security fixes are applied to the latest commit on `main`.

| Version | Supported |
|---------|-----------|
| `main` (latest) | Yes |
| Older commits / forks | No |

## What this project stores and what it does not

- **No account system, no user data, no database server.** The dashboard is a local Streamlit app; the only persistent stores are local files under `artifacts/` (market-data cache, trained model artifacts, JSON reports and the SQLite forecast ledger `artifacts/ledger/predictions.db`).
- **No API keys are required.** Market data is fetched from public endpoints. An optional `COINGECKO_API_KEY` may be placed in `.env` to raise rate limits; `.env` is gitignored and `.env.example` contains only empty placeholders.
- **No credentials are ever written to logs or artifacts.** Do not commit `.env`, `.streamlit/secrets.toml`, or shell history containing keys.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Use GitHub's private vulnerability reporting on the repository (`Security` tab → *Report a vulnerability*) and include:

- a description of the issue and its impact,
- steps to reproduce (or a proof of concept),
- affected files/commit and your environment.

You should receive an acknowledgement within a few days. This is a volunteer-maintained project, so please allow reasonable time for a fix before any public disclosure.

## Things worth reporting

- Any way a malicious or corrupted market-data response could cause code execution, path traversal or writes outside `artifacts/` (cache files, ledger, reports).
- Ledger integrity weaknesses: the prediction ledger is designed to be append-only and tamper-evident via a SHA-256 hash chain (`forecasting/tracker.py`). A way to silently rewrite or delete records without detection is a valid report.
- Artifact deserialization concerns. Trained models are persisted from trusted local training runs; `joblib`/`torch.load` payloads are **not safe to load from untrusted sources**. Treat `artifacts/models/`, `artifacts/cache/` and `artifacts/ledger/` from someone else's machine as untrusted input. (The torch loader is restricted to tensor weights via `weights_only=True` where supported; joblib files are still pickle-based.)
- Dependency vulnerabilities with a realistic attack path in this app (Streamlit rendering, Plotly, pandas/numpy parsing, `requests` fetching).

## Out of scope

- Financial losses or trading decisions made using the forecasts. The platform is a research and education tool; forecasts are statistical estimates, not investment advice.
- Issues that require the attacker to already control your local machine, Python environment or a modified copy of the repo.
- Missing hardening headers on a local Streamlit development server.
- Rate limiting or terms-of-service questions about the public market-data providers (Binance, Kraken, Coinbase, CoinGecko). Use your own deployment responsibly and respect each provider's terms.

## Safe operating advice

- Run the dashboard on `localhost` or behind your own authenticated reverse proxy; it has no built-in authentication and exposes data-refresh actions.
- Keep dependencies current (`pip install -U -r requirements.txt`) inside the virtual environment.
- Never paste private keys, exchange credentials or API secrets into issues, the dashboard or chat.
- Delete `artifacts/` if you need a clean slate; it contains only re-creatable runtime data, but back up the ledger first if you want to keep the audit trail.
