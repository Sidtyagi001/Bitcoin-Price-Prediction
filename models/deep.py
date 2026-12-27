"""Deep sequence forecasters implemented with PyTorch (CPU friendly).

* LSTM / GRU: recurrent networks over the last ``seq_len`` daily log returns.
* N-BEATS: a modern, pure-MLP time-series architecture (Oreshkin et al., 2020)
  with doubly-residual blocks that forecast the next-step return directly.

All models are trained on standardised inputs/targets (statistics computed on
the training rows only), use early stopping on a chronological tail of the
training rows, and are fully seeded for reproducible CPU runs.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn

from config.logging_setup import get_logger
from config.settings import get_settings
from models.base import BaseForecaster

log = get_logger("models.deep")


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _configure_threads() -> None:
    n = get_settings().torch_num_threads
    if n > 0:
        torch.set_num_threads(min(n, os.cpu_count() or 1))


class _RNNNet(nn.Module):
    def __init__(self, cell: str, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x.unsqueeze(-1))
        return self.head(out[:, -1, :]).squeeze(-1)


class _NBeatsBlock(nn.Module):
    def __init__(self, seq_len: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(seq_len, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.theta_forecast = nn.Linear(hidden, 1)
        self.theta_backcast = nn.Linear(hidden, seq_len)

    def forward(self, x: torch.Tensor):
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.theta_backcast(h), self.theta_forecast(h)


class _NBeatsNet(nn.Module):
    def __init__(self, seq_len: int, hidden: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_NBeatsBlock(seq_len, hidden) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        forecast = torch.zeros(x.shape[0], device=x.device)
        for block in self.blocks:
            backcast, f = block(residual)
            residual = residual - backcast
            forecast = forecast + f.squeeze(-1)
        return forecast


class TorchSequenceForecaster(BaseForecaster):
    """Base class for PyTorch sequence models (architecture chosen by subclass)."""

    kind = "sequence"
    cell = "lstm"  # "lstm" | "gru" | "nbeats"

    def __init__(self, params: Optional[Dict[str, Any]] = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.seq_len_: Optional[int] = None
        self.net_: Optional[nn.Module] = None
        self.x_mean_: float = 0.0
        self.x_std_: float = 1.0
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0

    # ---- architecture ----------------------------------------------------
    def _build_net(self, seq_len: int) -> nn.Module:
        p = self.params
        if self.cell in ("lstm", "gru"):
            return _RNNNet(
                cell=self.cell,
                hidden_size=int(p.get("hidden_size", 32)),
                num_layers=int(p.get("num_layers", 1)),
                dropout=float(p.get("dropout", 0.0)),
            )
        return _NBeatsNet(
            seq_len=seq_len,
            hidden=int(p.get("hidden_size", 64)),
            num_blocks=int(p.get("num_blocks", 2)),
        )

    def _net_kwargs(self) -> Dict[str, Any]:
        p = self.params
        if self.cell in ("lstm", "gru"):
            return {
                "hidden_size": int(p.get("hidden_size", 32)),
                "num_layers": int(p.get("num_layers", 1)),
                "dropout": float(p.get("dropout", 0.0)),
            }
        return {"hidden_size": int(p.get("hidden_size", 64)), "num_blocks": int(p.get("num_blocks", 2))}

    # ---- training --------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchSequenceForecaster":
        _seed_everything(self.seed)
        _configure_threads()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("sequence model expects X with shape (n, seq_len)")
        n, seq_len = X.shape
        self.seq_len_ = seq_len

        # Standardisation statistics from the training rows only.
        self.x_mean_ = float(X.mean())
        self.x_std_ = float(X.std()) or 1.0
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        Xs = (X - self.x_mean_) / self.x_std_
        ys = (y - self.y_mean_) / self.y_std_

        p = self.params
        epochs = int(p.get("epochs", 60))
        patience = int(p.get("patience", 10))
        batch_size = int(p.get("batch_size", 64))
        lr = float(p.get("learning_rate", 1e-3))

        # Chronological internal validation tail for early stopping.
        n_val = max(1, int(round(n * 0.15))) if n >= 20 else 0
        n_tr = n - n_val
        Xtr, ytr = torch.from_numpy(Xs[:n_tr]), torch.from_numpy(ys[:n_tr])
        Xva, yva = torch.from_numpy(Xs[n_tr:]), torch.from_numpy(ys[n_tr:])

        self.net_ = self._build_net(seq_len)
        optimiser = torch.optim.Adam(self.net_.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        rng = np.random.default_rng(self.seed)

        best_val = float("inf")
        best_state = copy.deepcopy(self.net_.state_dict())
        bad_epochs = 0
        for epoch in range(epochs):
            self.net_.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                optimiser.zero_grad()
                loss = loss_fn(self.net_(Xtr[idx]), ytr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), max_norm=1.0)
                optimiser.step()
            if n_val:
                self.net_.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(self.net_(Xva), yva).item())
                if val_loss < best_val - 1e-7:
                    best_val = val_loss
                    best_state = copy.deepcopy(self.net_.state_dict())
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= patience:
                        break
        self.net_.load_state_dict(best_state)
        self.net_.eval()
        self._mark_fitted(n)
        log.debug("%s fitted on %d windows (seq_len=%d, best_val=%.5f)", self.name, n, seq_len, best_val)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=np.float32)
        Xs = (X - self.x_mean_) / self.x_std_
        self.net_.eval()
        with torch.no_grad():
            pred = self.net_(torch.from_numpy(np.ascontiguousarray(Xs))).numpy()
        return (pred * self.y_std_ + self.y_mean_).astype(float)

    # ---- persistence -----------------------------------------------------
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net_.state_dict(),
                "net_kwargs": self._net_kwargs(),
                "cell": self.cell,
                "seq_len": int(self.seq_len_ or 0),
                "x_mean": self.x_mean_,
                "x_std": self.x_std_,
                "y_mean": self.y_mean_,
                "y_std": self.y_std_,
                "params": self.params,
                "seed": self.seed,
                "training_samples": self.training_samples_,
                "trained_at": self.trained_at_ or "",
                "feature_names": self.feature_names_ or [],
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "TorchSequenceForecaster":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        model = cls(params=payload.get("params", {}), seed=int(payload.get("seed", 42)))
        # The checkpoint records which architecture it holds (lstm / gru / nbeats); trust the
        # artifact, not the default class attribute, so loading through the base class works.
        saved_cell = payload.get("cell")
        if saved_cell in ("lstm", "gru", "nbeats"):
            model.cell = saved_cell
        model.seq_len_ = int(payload["seq_len"])
        if model.cell in ("lstm", "gru"):
            kw = payload["net_kwargs"]
            model.net_ = _RNNNet(model.cell, int(kw["hidden_size"]), int(kw["num_layers"]), float(kw["dropout"]))
        else:
            kw = payload["net_kwargs"]
            model.net_ = _NBeatsNet(model.seq_len_, int(kw["hidden_size"]), int(kw["num_blocks"]))
        model.net_.load_state_dict(payload["state_dict"])
        model.net_.eval()
        model.x_mean_, model.x_std_ = float(payload["x_mean"]), float(payload["x_std"])
        model.y_mean_, model.y_std_ = float(payload["y_mean"]), float(payload["y_std"])
        model.training_samples_ = int(payload.get("training_samples", 0))
        model.trained_at_ = payload.get("trained_at") or None
        model.feature_names_ = list(payload.get("feature_names") or [])
        return model

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d["seq_len"] = self.seq_len_
        return d


class LSTMForecaster(TorchSequenceForecaster):
    name = "lstm"
    cell = "lstm"


class GRUForecaster(TorchSequenceForecaster):
    name = "gru"
    cell = "gru"


class NBeatsForecaster(TorchSequenceForecaster):
    name = "nbeats"
    cell = "nbeats"
