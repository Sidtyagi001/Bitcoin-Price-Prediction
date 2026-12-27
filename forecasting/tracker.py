"""Append-only prediction ledger ("Prediction vs Reality Tracker").

Integrity model
---------------
* A forecast row is written **once**, when the forecast is generated, with all
  inputs (origin price, data timestamp, model version, horizon, target date).
* Rows are chained: ``record_hash = sha256(prev_hash + canonical_payload)``.
  Editing or deleting a historical row breaks :func:`verify_chain`.
* The only permitted update is *resolution*: filling actual outcome columns for
  a ``pending`` row once the target date has passed. Forecast fields, origin
  price, model version and hashes are never updated.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.logging_setup import get_logger
from config.settings import ensure_directories, get_settings

log = get_logger("forecasting.tracker")

GENESIS_HASH = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT NOT NULL,
    model             TEXT NOT NULL,
    model_label       TEXT,
    model_version     TEXT NOT NULL,
    horizon           INTEGER NOT NULL,
    origin_date       TEXT NOT NULL,
    target_date       TEXT NOT NULL,
    origin_price      REAL NOT NULL,
    predicted_price   REAL NOT NULL,
    interval_low      REAL,
    interval_high     REAL,
    interval_coverage REAL,
    interval_basis    TEXT,
    input_data_until  TEXT,
    data_source       TEXT,
    data_status       TEXT,
    status            TEXT NOT NULL DEFAULT 'pending',
    actual_price      REAL,
    actual_date       TEXT,
    resolved_at       TEXT,
    abs_error         REAL,
    pct_error         REAL,
    directional_correct INTEGER,
    prev_hash         TEXT NOT NULL,
    record_hash       TEXT NOT NULL,
    UNIQUE (model, model_version, horizon, origin_date)
)
"""

FORECAST_FIELDS = (
    "created_at",
    "model",
    "model_label",
    "model_version",
    "horizon",
    "origin_date",
    "target_date",
    "origin_price",
    "predicted_price",
    "interval_low",
    "interval_high",
    "interval_coverage",
    "interval_basis",
    "input_data_until",
    "data_source",
    "data_status",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def db_path() -> Path:
    settings = ensure_directories()
    return settings.ledger_dir / "predictions.db"


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = Path(path) if path else db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(SCHEMA)
    return conn


def compute_hash(prev_hash: str, payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256((prev_hash + "|" + canonical).encode("utf-8")).hexdigest()


def _payload_from_row(row: Any) -> Dict[str, Any]:
    return {k: row[k] for k in FORECAST_FIELDS}


def record_forecast(forecast: Any, path: Optional[Path] = None) -> Tuple[int, bool]:
    """Append a forecast to the ledger. Returns ``(row_id, created)``.

    ``forecast`` may be a :class:`forecasting.predictor.ForecastResult` or a
    mapping with the same keys. Duplicate (model, version, horizon, origin)
    entries are ignored and the existing id is returned.
    """
    data = forecast.to_dict() if hasattr(forecast, "to_dict") else dict(forecast)
    payload = {
        "created_at": data.get("created_at") or _now_iso(),
        "model": data["model"],
        "model_label": data.get("label") or data.get("model_label") or data["model"],
        "model_version": data["model_version"],
        "horizon": int(data["horizon"]),
        "origin_date": str(data["origin_date"])[:10],
        "target_date": str(data["target_date"])[:10],
        "origin_price": float(data["origin_close"] if "origin_close" in data else data["origin_price"]),
        "predicted_price": float(data["predicted_price"]),
        "interval_low": float(data["interval_low"]) if data.get("interval_low") is not None else None,
        "interval_high": float(data["interval_high"]) if data.get("interval_high") is not None else None,
        "interval_coverage": float(data["interval_coverage"]) if data.get("interval_coverage") is not None else None,
        "interval_basis": data.get("interval_basis"),
        "input_data_until": data.get("input_data_until"),
        "data_source": data.get("data_source"),
        "data_status": data.get("data_status"),
    }
    with closing(_connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT id FROM predictions WHERE model=? AND model_version=? AND horizon=? AND origin_date=?",
            (payload["model"], payload["model_version"], payload["horizon"], payload["origin_date"]),
        ).fetchone()
        if existing:
            conn.rollback()
            return int(existing["id"]), False
        last = conn.execute("SELECT record_hash FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = last["record_hash"] if last else GENESIS_HASH
        record_hash = compute_hash(prev_hash, payload)
        cur = conn.execute(
            f"""INSERT INTO predictions ({", ".join(FORECAST_FIELDS)}, status, prev_hash, record_hash)
                VALUES ({", ".join(["?"] * len(FORECAST_FIELDS))}, 'pending', ?, ?)""",
            [payload[k] for k in FORECAST_FIELDS] + [prev_hash, record_hash],
        )
        conn.commit()
        return int(cur.lastrowid), True


def resolve_predictions(ohlcv: pd.DataFrame, path: Optional[Path] = None) -> Dict[str, int]:
    """Fill outcome columns for pending forecasts whose target date has passed.

    The actual price is the close of the bar on the target date. If that exact
    bar is missing, the first available bar *after* the target date is used and
    ``actual_date`` records the substitution. Nothing is ever interpolated.
    """
    if ohlcv is None or ohlcv.empty:
        return {"resolved": 0, "pending": 0, "waiting_for_data": 0}
    ts = pd.to_datetime(ohlcv["timestamp"]).dt.strftime("%Y-%m-%d")
    closes = pd.Series(ohlcv["close"].to_numpy(dtype=float), index=ts.to_numpy())
    closes = closes[~closes.index.duplicated(keep="last")].sort_index()
    dates = list(closes.index)

    resolved = 0
    waiting = 0
    with closing(_connect(path)) as conn:
        rows = conn.execute("SELECT * FROM predictions WHERE status='pending'").fetchall()
        for row in rows:
            target = row["target_date"]
            actual_date = None
            actual_price = None
            if target in closes.index:
                actual_date, actual_price = target, float(closes[target])
            else:
                later = [d for d in dates if d >= target]
                if later:
                    actual_date, actual_price = later[0], float(closes[later[0]])
            if actual_price is None:
                waiting += 1
                continue
            abs_error = abs(row["predicted_price"] - actual_price)
            pct_error = 100.0 * abs_error / actual_price if actual_price else None
            pred_up = (row["predicted_price"] - row["origin_price"]) >= 0
            actual_up = (actual_price - row["origin_price"]) >= 0
            conn.execute(
                """UPDATE predictions
                   SET status='resolved', actual_price=?, actual_date=?, resolved_at=?,
                       abs_error=?, pct_error=?, directional_correct=?
                   WHERE id=? AND status='pending'""",
                (actual_price, actual_date, _now_iso(), abs_error, pct_error, int(pred_up == actual_up), row["id"]),
            )
            resolved += 1
        conn.commit()
        pending = conn.execute("SELECT COUNT(*) AS c FROM predictions WHERE status='pending'").fetchone()["c"]
    return {"resolved": resolved, "pending": int(pending), "waiting_for_data": waiting}


def _rows_to_frame(rows: List[sqlite3.Row]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["id", *FORECAST_FIELDS, "status", "actual_price", "actual_date", "resolved_at", "abs_error", "pct_error", "directional_correct", "prev_hash", "record_hash"])
    return pd.DataFrame([dict(r) for r in rows])


def get_predictions(path: Optional[Path] = None, status: Optional[str] = None) -> pd.DataFrame:
    with closing(_connect(path)) as conn:
        if status:
            rows = conn.execute("SELECT * FROM predictions WHERE status=? ORDER BY id DESC", (status,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return _rows_to_frame(rows)


def get_predictions_for(model: str, horizon: int, path: Optional[Path] = None) -> pd.DataFrame:
    with closing(_connect(path)) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE model=? AND horizon=? ORDER BY id DESC", (model, int(horizon))
        ).fetchall()
    return _rows_to_frame(rows)


def summary(path: Optional[Path] = None) -> Dict[str, Any]:
    """Aggregate tracker statistics for the UI."""
    df = get_predictions(path)
    if df.empty:
        return {"total": 0, "pending": 0, "resolved": 0, "mae": None, "mape": None, "directional_accuracy": None, "by_model": [], "by_horizon": []}
    res = df[df["status"] == "resolved"].copy()
    out: Dict[str, Any] = {
        "total": int(len(df)),
        "pending": int((df["status"] == "pending").sum()),
        "resolved": int(len(res)),
        "mae": float(res["abs_error"].mean()) if len(res) else None,
        "mape": float(res["pct_error"].mean()) if len(res) and res["pct_error"].notna().any() else None,
        "directional_accuracy": float(res["directional_correct"].mean()) if len(res) else None,
        "by_model": [],
        "by_horizon": [],
    }
    if len(res):
        for (model, label), g in res.groupby(["model", "model_label"], dropna=False):
            out["by_model"].append(
                {
                    "model": model,
                    "label": label or model,
                    "resolved": int(len(g)),
                    "pending": int(((df["model"] == model) & (df["status"] == "pending")).sum()),
                    "mae": float(g["abs_error"].mean()),
                    "mape": float(g["pct_error"].mean()) if g["pct_error"].notna().any() else None,
                    "directional_accuracy": float(g["directional_correct"].mean()),
                }
            )
        out["by_model"].sort(key=lambda r: (r["mae"] is None, r["mae"] or 0))
        for h, g in res.groupby("horizon"):
            out["by_horizon"].append(
                {
                    "horizon": int(h),
                    "resolved": int(len(g)),
                    "mae": float(g["abs_error"].mean()),
                    "mape": float(g["pct_error"].mean()) if g["pct_error"].notna().any() else None,
                    "directional_accuracy": float(g["directional_correct"].mean()),
                }
            )
    return out


def verify_chain(path: Optional[Path] = None) -> Tuple[bool, List[int]]:
    """Recompute the hash chain; returns ``(ok, ids_of_broken_rows)``."""
    with closing(_connect(path)) as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id ASC").fetchall()
    prev = GENESIS_HASH
    broken: List[int] = []
    for r in rows:
        payload = _payload_from_row(r)
        if r["prev_hash"] != prev or compute_hash(prev, payload) != r["record_hash"]:
            broken.append(int(r["id"]))
        prev = r["record_hash"]
    return (len(broken) == 0), broken
