"""Model registry: name -> class, defaults from ``config/models.yaml``."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from config.registry import load_model_config
from models.base import BaseForecaster
from models.deep import GRUForecaster, LSTMForecaster, NBeatsForecaster
from models.tabular import (
    LinearRegressionForecaster,
    LightGBMForecaster,
    RandomForestForecaster,
    SVRForecaster,
    XGBoostForecaster,
)

MODEL_REGISTRY: Dict[str, Type[BaseForecaster]] = {
    "linear_regression": LinearRegressionForecaster,
    "random_forest": RandomForestForecaster,
    "xgboost": XGBoostForecaster,
    "lightgbm": LightGBMForecaster,
    "svr": SVRForecaster,
    "lstm": LSTMForecaster,
    "gru": GRUForecaster,
    "nbeats": NBeatsForecaster,
}

TABULAR_MODELS = [k for k, c in MODEL_REGISTRY.items() if c.kind == "tabular"]
SEQUENCE_MODELS = [k for k, c in MODEL_REGISTRY.items() if c.kind == "sequence"]


def available_models() -> List[Dict[str, Any]]:
    """Registry metadata for UI and docs."""
    cfg = load_model_config().get("models", {})
    out = []
    for name, cls in MODEL_REGISTRY.items():
        entry = cfg.get(name, {})
        out.append(
            {
                "name": name,
                "label": entry.get("label", name),
                "kind": cls.kind,
                "params": entry.get("params", {}),
            }
        )
    return out


def resolve_model_names(names: Optional[List[str]] = None) -> List[str]:
    """Expand ``None``/'all' to every registered model; validate unknown names."""
    if not names or names == ["all"]:
        return list(MODEL_REGISTRY)
    resolved: List[str] = []
    for n in names:
        if n not in MODEL_REGISTRY:
            raise KeyError(f"Unknown model '{n}'. Available: {', '.join(MODEL_REGISTRY)}")
        if n not in resolved:
            resolved.append(n)
    return resolved


def create_model(name: str, overrides: Optional[Dict[str, Any]] = None, seed: Optional[int] = None) -> BaseForecaster:
    """Instantiate a model with YAML defaults merged with ``overrides``."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {', '.join(MODEL_REGISTRY)}")
    cfg = load_model_config()
    params = dict(cfg.get("models", {}).get(name, {}).get("params", {}) or {})
    if overrides:
        params.update(overrides)
    return MODEL_REGISTRY[name](params=params, seed=int(seed if seed is not None else cfg.get("seed", 42)))
