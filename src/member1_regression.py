"""Member 1: predictive modelling of the Green Score."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE


def _candidates() -> dict[str, Any]:
    return {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=31,
            random_state=RANDOM_STATE,
        ),
    }


def train_green_score_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Select by validation MAE and evaluate once on the test split."""
    validation_mae: dict[str, float] = {}
    candidates = _candidates()
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        validation_mae[name] = float(
            mean_absolute_error(y_validation, model.predict(x_validation))
        )

    selected_name = min(validation_mae, key=validation_mae.get)
    selected_model = candidates[selected_name]
    predictions = np.clip(selected_model.predict(x_test), 0, 100)
    metrics = {
        "selected_model": selected_name,
        "candidate_validation_mae": validation_mae,
        "test_mae": float(mean_absolute_error(y_test, predictions)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "test_r2": float(r2_score(y_test, predictions)),
        "target_note": (
            "Green Score is a project-defined recovery/composting value by "
            "material class; RealWaste does not supply this target."
        ),
    }
    return selected_model, predictions, metrics
