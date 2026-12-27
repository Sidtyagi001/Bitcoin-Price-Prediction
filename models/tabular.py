"""Tabular regression forecasters: Linear, Random Forest, XGBoost, LightGBM, SVR."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config.logging_setup import get_logger
from models.base import BaseForecaster, normalise_importance

log = get_logger("models.tabular")


class SklearnForecaster(BaseForecaster):
    """Base class for sklearn-compatible regressors. Inputs are standardised."""

    kind = "tabular"
    estimator_factory = None  # type: ignore[assignment]
    scale: bool = True
    importance_mode: str = "coef"  # "coef" | "tree" | None

    def _make_estimator(self) -> Any:
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SklearnForecaster":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        est = self._make_estimator()
        if self.scale:
            self.model_ = Pipeline([("scaler", StandardScaler()), ("regressor", est)])
        else:
            self.model_ = est
        self.model_.fit(X, y)
        self._mark_fitted(len(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.asarray(self.model_.predict(X), dtype=float).ravel()

    def _raw_importance(self):
        est = self.model_.named_steps["regressor"] if self.scale else self.model_
        names = self.feature_names_
        if names is None:
            return None, None
        if self.importance_mode == "coef" and hasattr(est, "coef_"):
            return names, np.ravel(est.coef_)
        if self.importance_mode == "tree" and hasattr(est, "feature_importances_"):
            return names, est.feature_importances_
        return None, None

    def feature_importance(self) -> Optional[Dict[str, float]]:
        names, values = self._raw_importance()
        if names is None:
            return None
        return normalise_importance(names, values)


class LinearRegressionForecaster(SklearnForecaster):
    name = "linear_regression"
    importance_mode = "coef"

    def _make_estimator(self):
        return LinearRegression()


class RandomForestForecaster(SklearnForecaster):
    name = "random_forest"
    scale = False
    importance_mode = "tree"

    def _make_estimator(self):
        p = self.params
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 400)),
            max_depth=p.get("max_depth", 8),
            min_samples_leaf=int(p.get("min_samples_leaf", 5)),
            max_features=p.get("max_features", 0.7),
            random_state=self.seed,
            n_jobs=-1,
        )


class XGBoostForecaster(SklearnForecaster):
    name = "xgboost"
    scale = False
    importance_mode = "tree"

    def _make_estimator(self):
        from xgboost import XGBRegressor

        p = self.params
        return XGBRegressor(
            n_estimators=int(p.get("n_estimators", 500)),
            max_depth=int(p.get("max_depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            min_child_weight=float(p.get("min_child_weight", 3)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            random_state=self.seed,
            n_jobs=2,
            tree_method="hist",
        )


class LightGBMForecaster(SklearnForecaster):
    name = "lightgbm"
    scale = False
    importance_mode = "tree"

    def _make_estimator(self):
        from lightgbm import LGBMRegressor

        p = self.params
        return LGBMRegressor(
            n_estimators=int(p.get("n_estimators", 500)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            num_leaves=int(p.get("num_leaves", 15)),
            min_child_samples=int(p.get("min_child_samples", 20)),
            subsample=float(p.get("subsample", 0.8)),
            subsample_freq=int(p.get("subsample_freq", 1)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            random_state=self.seed,
            n_jobs=2,
            verbose=-1,
        )


class SVRForecaster(SklearnForecaster):
    name = "svr"
    scale = True
    importance_mode = ""  # kernel model: no native feature importance

    def _make_estimator(self):
        p = self.params
        return SVR(
            C=float(p.get("C", 0.5)),
            epsilon=float(p.get("epsilon", 0.005)),
            gamma=p.get("gamma", "scale"),
            kernel=str(p.get("kernel", "rbf")),
        )
