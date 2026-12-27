"""Logging helpers. Console logs always; rotating file log in artifacts/logs."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config.settings import get_settings

_CONFIGURED = False
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    settings = get_settings()
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("bitcoin_ai")
    root.setLevel(getattr(logging, settings.log_level, logging.INFO))
    root.propagate = False
    if not root.handlers:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        root.addHandler(console)
        file_handler = RotatingFileHandler(
            settings.logs_dir / "platform.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger (``bitcoin_ai.<name>``)."""
    _configure_root()
    return logging.getLogger(f"bitcoin_ai.{name}")
