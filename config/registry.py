"""Loader for ``config/models.yaml``."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict

import yaml

from config.settings import get_settings


@lru_cache(maxsize=1)
def load_model_config() -> Dict[str, Any]:
    """Return the parsed model registry configuration."""
    settings = get_settings()
    with open(settings.model_config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def model_label(name: str) -> str:
    """Human readable model name, falling back to the raw key."""
    cfg = load_model_config().get("models", {})
    return cfg.get(name, {}).get("label", name)
