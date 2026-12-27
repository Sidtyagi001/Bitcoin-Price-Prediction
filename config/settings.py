"""Centralized, environment-driven configuration.

All paths are resolved relative to the repository root so the application can
be launched from any working directory. Secrets are only ever read from the
environment (optionally seeded from a local ``.env`` file) and are never
written to logs or artifacts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    """Resolve an optional path override from the environment (used by tests and custom deployments)."""
    raw = os.getenv(name, "").strip()
    return Path(raw).expanduser().resolve() if raw else default


def _artifacts_dir() -> Path:
    return _env_path("ARTIFACTS_DIR", BASE_DIR / "artifacts")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings."""

    base_dir: Path = BASE_DIR
    # ---- directories -----------------------------------------------------
    config_dir: Path = BASE_DIR / "config"
    raw_data_path: Path = field(default_factory=lambda: _env_path("RAW_DATA_PATH", BASE_DIR / "data" / "raw" / "bitcoin_dataset.csv"))
    artifacts_dir: Path = field(default_factory=_artifacts_dir)
    cache_dir: Path = field(default_factory=lambda: _artifacts_dir() / "cache")
    models_dir: Path = field(default_factory=lambda: _artifacts_dir() / "models")
    ledger_dir: Path = field(default_factory=lambda: _artifacts_dir() / "ledger")
    reports_dir: Path = field(default_factory=lambda: _artifacts_dir() / "reports")
    logs_dir: Path = field(default_factory=lambda: _artifacts_dir() / "logs")
    docs_images_dir: Path = BASE_DIR / "docs" / "images"
    model_config_path: Path = field(default_factory=lambda: _env_path("MODEL_CONFIG_PATH", BASE_DIR / "config" / "models.yaml"))

    # ---- market data -----------------------------------------------------
    symbol: str = field(default_factory=lambda: os.getenv("BTC_SYMBOL", "BTC/USD"))
    providers: List[str] = field(
        default_factory=lambda: [
            p.strip().lower()
            for p in os.getenv("MARKET_PROVIDERS", "binance,kraken,coinbase,coingecko").split(",")
            if p.strip()
        ]
    )
    http_timeout: int = field(default_factory=lambda: _env_int("MARKET_HTTP_TIMEOUT", 15))
    cache_ttl_intraday_minutes: int = field(default_factory=lambda: _env_int("CACHE_TTL_INTRADAY_MINUTES", 15))
    cache_ttl_daily_minutes: int = field(default_factory=lambda: _env_int("CACHE_TTL_DAILY_MINUTES", 360))
    coingecko_api_key: str = field(default_factory=lambda: os.getenv("COINGECKO_API_KEY", "").strip())

    # ---- reproducibility / runtime --------------------------------------
    random_seed: int = field(default_factory=lambda: _env_int("RANDOM_SEED", 42))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    torch_num_threads: int = field(default_factory=lambda: _env_int("TORCH_NUM_THREADS", 2))

    # ---- modelling defaults ----------------------------------------------
    default_horizons: tuple = (1, 7, 30)
    sequence_length: int = 30
    history_start: str = "2017-08-17"  # first day of Binance BTC/USDT daily history

    def ensure_dirs(self) -> None:
        for d in (
            self.cache_dir,
            self.models_dir,
            self.ledger_dir,
            self.reports_dir,
            self.logs_dir,
            self.docs_images_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton settings object."""
    return Settings()


def ensure_directories() -> Settings:
    """Create runtime directories if missing and return the settings."""
    s = get_settings()
    s.ensure_dirs()
    return s
