"""Model abstractions shared by tabular and sequence forecasters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np


class BaseForecaster(ABC):
    """Common interface: fit on a design matrix, predict a forward log return.

    * ``kind == "tabular"``  -> ``X`` has shape ``(n, n_features)``
    * ``kind == "sequence"`` -> ``X`` has shape ``(n, seq_len)``
    """

    name: str = "base"
    kind: str = "tabular"

    def __init__(self, params: Optional[Dict[str, Any]] = None, seed: int = 42) -> None:
        self.params: Dict[str, Any] = dict(params or {})
        self.seed = int(seed)
        self.feature_names_: Optional[list] = None
        self.training_samples_: int = 0
        self.trained_at_: Optional[str] = None

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseForecaster":
        """Train the model and return ``self``."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict forward log returns for each row of ``X``."""

    def feature_importance(self) -> Optional[Dict[str, float]]:
        """Normalised feature importance (tabular models) or ``None``."""
        return None

    def _mark_fitted(self, n: int) -> None:
        self.training_samples_ = int(n)
        self.trained_at_ = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---- persistence -----------------------------------------------------
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaseForecaster":
        return joblib.load(Path(path))

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "params": self.params, "seed": self.seed}


def normalise_importance(names, values) -> Dict[str, float]:
    """Return a name -> share mapping sorted descending (sums to 1 when possible)."""
    arr = np.abs(np.asarray(values, dtype=float))
    total = float(arr.sum())
    if total <= 0 or not np.isfinite(total):
        return {}
    return {str(n): float(v / total) for n, v in sorted(zip(names, arr), key=lambda t: -t[1])}
