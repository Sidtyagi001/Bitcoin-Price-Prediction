"""Tests for every registered model: fit/predict behaviour and save/load roundtrips."""
import numpy as np
import pytest

from models.deep import GRUForecaster, LSTMForecaster, NBeatsForecaster, TorchSequenceForecaster
from models.registry import MODEL_REGISTRY, create_model, resolve_model_names
from models.tabular import SklearnForecaster

TABULAR_SMALL = {
    "linear_regression": {},
    "random_forest": {"n_estimators": 20, "max_depth": 4},
    "xgboost": {"n_estimators": 20, "max_depth": 3},
    "lightgbm": {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 10},
    "svr": {"C": 0.5, "epsilon": 0.01},
}
DEEP_SMALL = {"epochs": 3, "patience": 3, "batch_size": 32, "hidden_size": 8}


def _tabular_data(n=150, d=6, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, d))
    # A clearly learnable signal on two features + small noise, so every model family can fit it.
    beta = np.array([0.02, -0.01, 0.0, 0.0, 0.0, 0.0])
    y = X @ beta + rng.normal(0, 0.002, n)
    return X, y


def _sequence_data(n=140, seq_len=12, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.02, size=(n, seq_len))
    y = 0.3 * X[:, -1] - 0.15 * X[:, -3] + rng.normal(0, 0.01, n)
    return X, y


def test_registry_has_eight_models():
    assert list(MODEL_REGISTRY) == [
        "linear_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "svr",
        "lstm",
        "gru",
        "nbeats",
    ]
    assert resolve_model_names(["all"]) == list(MODEL_REGISTRY)
    assert resolve_model_names(None) == list(MODEL_REGISTRY)
    assert resolve_model_names(["svr", "svr", "lstm"]) == ["svr", "lstm"]
    with pytest.raises(KeyError):
        resolve_model_names(["does_not_exist"])
    with pytest.raises(KeyError):
        create_model("does_not_exist")


@pytest.mark.parametrize("name", sorted(TABULAR_SMALL))
def test_tabular_models_fit_predict_and_roundtrip(name, tmp_path):
    X, y = _tabular_data()
    model = create_model(name, overrides=TABULAR_SMALL[name], seed=42)
    model.feature_names_ = [f"f{i}" for i in range(X.shape[1])]
    assert isinstance(model, SklearnForecaster) and model.kind == "tabular"
    model.fit(X[:110], y[:110])
    pred = model.predict(X[110:])
    assert pred.shape == (40,)
    assert np.isfinite(pred).all()
    # The synthetic signal is learnable: predictions on held-out rows correlate strongly with y.
    assert np.corrcoef(pred, y[110:])[0, 1] > 0.6

    # Single-row prediction (the inference path) works too.
    one = model.predict(X[110:111])
    assert one.shape == (1,) and np.isfinite(one[0])

    path = tmp_path / f"{name}.joblib"
    model.save(path)
    assert path.exists()
    loaded = MODEL_REGISTRY[name].load(path)
    np.testing.assert_allclose(loaded.predict(X[110:]), pred, rtol=1e-12, atol=1e-12)
    assert loaded.training_samples_ == 110


@pytest.mark.parametrize("name", sorted(TABULAR_SMALL))
def test_tabular_feature_importance(name):
    X, y = _tabular_data()
    model = create_model(name, overrides=TABULAR_SMALL[name], seed=42)
    model.feature_names_ = [f"f{i}" for i in range(X.shape[1])]
    model.fit(X, y)
    imp = model.feature_importance()
    if name == "svr":
        assert imp is None  # kernel model: no native importance, never fabricated
    else:
        assert imp is not None and set(imp) == set(model.feature_names_)
        assert sum(imp.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(v >= 0 for v in imp.values())


def test_tree_models_are_deterministic_with_fixed_seed():
    X, y = _tabular_data()
    for name in ("random_forest", "xgboost", "lightgbm", "linear_regression"):
        a = create_model(name, overrides=TABULAR_SMALL[name], seed=7).fit(X[:110], y[:110]).predict(X[110:])
        b = create_model(name, overrides=TABULAR_SMALL[name], seed=7).fit(X[:110], y[:110]).predict(X[110:])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


@pytest.mark.parametrize("name,cls,cell", [("lstm", LSTMForecaster, "lstm"), ("gru", GRUForecaster, "gru"), ("nbeats", NBeatsForecaster, "nbeats")])
def test_deep_models_fit_predict_and_roundtrip(name, cls, cell, tmp_path):
    X, y = _sequence_data()
    model = create_model(name, overrides=DEEP_SMALL, seed=42)
    assert isinstance(model, cls) and model.kind == "sequence" and model.cell == cell
    model.fit(X[:110], y[:110])
    pred = model.predict(X[110:])
    assert pred.shape == (30,) and np.isfinite(pred).all()
    one = model.predict(X[110:111])
    assert one.shape == (1,) and np.isfinite(one[0])

    path = tmp_path / f"{name}.pt"
    model.save(path)
    # The production loader loads every sequence artifact through the base class;
    # the architecture must come from the checkpoint, not from the class default.
    loaded = TorchSequenceForecaster.load(path)
    assert type(loaded) is TorchSequenceForecaster
    assert loaded.cell == cell
    assert loaded.seq_len_ == X.shape[1]
    np.testing.assert_allclose(loaded.predict(X[110:]), pred, rtol=1e-6, atol=1e-6)
    # Also loadable through the concrete subclass.
    loaded2 = cls.load(path)
    np.testing.assert_allclose(loaded2.predict(X[110:111]), one, rtol=1e-6, atol=1e-6)


def test_deep_models_reject_unfitted_predict():
    model = LSTMForecaster(params=DEEP_SMALL)
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((2, 12)))


def test_deep_model_training_is_seeded():
    X, y = _sequence_data()
    a = NBeatsForecaster(params=DEEP_SMALL, seed=123).fit(X[:100], y[:100]).predict(X[100:])
    b = NBeatsForecaster(params=DEEP_SMALL, seed=123).fit(X[:100], y[:100]).predict(X[100:])
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)


def test_create_model_merges_yaml_defaults_with_overrides():
    model = create_model("random_forest", overrides={"n_estimators": 7}, seed=99)
    assert model.params["n_estimators"] == 7
    assert "max_depth" in model.params  # default kept from config/models.yaml
    assert model.seed == 99
