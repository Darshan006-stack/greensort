"""Member 2: waste-material classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASSES, RANDOM_STATE


def _candidates() -> dict[str, Any]:
    return {
        "logistic_regression_c0.1": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.1,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "logistic_regression_c1": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(256,),
                        alpha=0.01,
                        max_iter=80,
                        early_stopping=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def train_waste_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]:
    """Select by validation macro F1 and evaluate once on the test split."""
    validation_f1: dict[str, float] = {}
    candidates = _candidates()
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        validation_f1[name] = float(
            f1_score(
                y_validation,
                model.predict(x_validation),
                average="macro",
                zero_division=0,
            )
        )

    selected_name = max(validation_f1, key=validation_f1.get)
    selected_model = candidates[selected_name]
    predictions = selected_model.predict(x_test)
    probabilities = selected_model.predict_proba(x_test)
    # Align probability columns to the fixed CLASSES order.
    aligned = np.zeros((len(x_test), len(CLASSES)), dtype=float)
    for column, label in enumerate(selected_model.classes_):
        aligned[:, CLASSES.index(str(label))] = probabilities[:, column]

    metrics = {
        "selected_model": selected_name,
        "candidate_validation_macro_f1": validation_f1,
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_macro_precision": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "test_macro_recall": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "test_macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "labels": CLASSES,
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=CLASSES
        ).astype(int).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }
    return selected_model, predictions, aligned, metrics
