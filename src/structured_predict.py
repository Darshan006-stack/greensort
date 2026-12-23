"""Prediction helpers for the structured municipal module (Member 4 glue).

All structured data behind these models is SIMULATED prototype data (see
``src/structured_data.py``) - not real municipal records.  Models are trained
by ``train_structured.py`` and saved under ``models/structured/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, OUTPUT_DIR, PROJECT_ROOT
from .structured_data import (
    BATCH_CSV,
    CATEGORIES,
    COMPOSITION_COLUMNS,
    DAILY_CSV,
    SIMULATED_NOTE,
    is_holiday,
)

STRUCTURED_MODEL_DIR = MODEL_DIR / "structured"
FORECAST_MODEL_PATH = STRUCTURED_MODEL_DIR / "forecast_model.joblib"
TABULAR_MODEL_PATH = STRUCTURED_MODEL_DIR / "tabular_classifier.joblib"
CLUSTER_MODEL_PATH = STRUCTURED_MODEL_DIR / "area_cluster_model.joblib"
STRUCTURED_METRICS_PATH = OUTPUT_DIR / "structured_metrics.json"
CLUSTER_PROFILES_PATH = OUTPUT_DIR / "structured_cluster_profiles.csv"

# Segregation guidance shown for each tabular category.
SEGREGATION_GUIDANCE = {
    "organic": ("Green bin - wet/organic",
                "Send to composting/biogas. Keep plastic and glass out; high-moisture loads should be collected daily."),
    "paper": ("Blue bin - dry recyclable",
              "Keep clean and dry. Wet or food-soiled paper goes to reject, not recycling."),
    "plastic": ("Blue bin - dry recyclable",
                "Empty, rinse and bale by polymer type where possible. Film plastic needs a separate stream."),
    "glass": ("Blue bin - dry recyclable",
              "Handle carefully, keep separate from other dry waste to avoid breakage contamination."),
    "metal": ("Blue bin - dry recyclable",
              "High recovery value - prioritise for scrap/recycling collection; rinse food residue."),
    "cardboard": ("Blue bin - dry recyclable",
                  "Flatten and keep dry; schedule bulk pickup for commercial loads."),
    "textile": ("Dry waste - textile collection",
                "Route to reuse/recycling collection; wet or soiled textiles go to reject."),
    "mixed_reject": ("Reject/manual check",
                     "Do not mix with recyclables. Send for manual sorting; high contamination needs source-level segregation follow-up."),
}

# Feature columns for the next-day forecast model.  A feature row dated t
# predicts waste_quantity_kg on t+1; every feature is known at end of day t
# (calendar features describe t+1, which is known in advance).
FORECAST_NUMERIC_FEATURES = [
    "lag_1_kg", "lag_7_kg", "rolling_7d_mean_kg", "rolling_28d_mean_kg",
    "population", "households", "commercial_share_pct",
    "rainfall_mm", "temperature_c", "segregation_rate_pct",
    "contamination_rate_pct", *COMPOSITION_COLUMNS,
    "target_dow_sin", "target_dow_cos", "target_month_sin", "target_month_cos",
    "target_is_holiday_festival",
]
FORECAST_CATEGORICAL_FEATURES = ["area"]
FORECAST_FEATURES = FORECAST_NUMERIC_FEATURES + FORECAST_CATEGORICAL_FEATURES

TABULAR_NUMERIC_FEATURES = [
    "collection_frequency_per_week", "weight_kg", "moisture_pct",
    "contamination_pct", "bulk_density_kg_m3", "volume_m3", *COMPOSITION_COLUMNS,
]
TABULAR_CATEGORICAL_FEATURES = ["area", "source", "collection_method"]
TABULAR_FEATURES = TABULAR_NUMERIC_FEATURES + TABULAR_CATEGORICAL_FEATURES

# Area-month clustering features (Member 3 structured).
CLUSTER_FEATURES = [
    "qty_per_household_kg", "commercial_share_pct", "segregation_rate_pct",
    "contamination_rate_pct", "rainfall_mm", *COMPOSITION_COLUMNS,
]


def build_forecast_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-free next-day forecasting rows from daily records.

    Row dated ``date`` (day t) carries features known at end of day t and
    ``target_quantity_kg`` = quantity on t+1 (``target_date``).  Lag/rolling
    features use only days <= t.  Rows without a next-day target or without
    28 days of history are dropped.
    """
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    for column in df.columns:  # recursive forecasting appends rows as objects
        if column not in ("date", "area"):
            df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.sort_values(["area", "date"]).reset_index(drop=True)
    grouped = df.groupby("area", sort=False)
    qty = grouped["waste_quantity_kg"]
    df["lag_1_kg"] = qty.shift(0)
    df["lag_7_kg"] = qty.shift(6)  # same weekday as the target day
    df["rolling_7d_mean_kg"] = qty.transform(lambda s: s.rolling(7).mean())
    df["rolling_28d_mean_kg"] = qty.transform(lambda s: s.rolling(28).mean())
    df["target_date"] = df["date"] + pd.Timedelta(days=1)
    df["target_quantity_kg"] = grouped["waste_quantity_kg"].shift(-1)
    dow = df["target_date"].dt.day_of_week.to_numpy(dtype=float)
    month = df["target_date"].dt.month.to_numpy(dtype=float)
    df["target_dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["target_dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["target_month_sin"] = np.sin(2 * np.pi * month / 12)
    df["target_month_cos"] = np.cos(2 * np.pi * month / 12)
    df["target_is_holiday_festival"] = is_holiday(df["target_date"])
    df = df.dropna(subset=["target_quantity_kg", "rolling_28d_mean_kg", "lag_7_kg"])
    return df.reset_index(drop=True)


def structured_models_available() -> bool:
    return FORECAST_MODEL_PATH.exists() and TABULAR_MODEL_PATH.exists()


class StructuredPredictor:
    """Load structured models and serve the Municipal planning tab."""

    def __init__(self, model_dir: str | Path = STRUCTURED_MODEL_DIR) -> None:
        model_dir = Path(model_dir)
        self.forecast_model = joblib.load(model_dir / FORECAST_MODEL_PATH.name)
        self.tabular_model = joblib.load(model_dir / TABULAR_MODEL_PATH.name)
        cluster_path = model_dir / CLUSTER_MODEL_PATH.name
        self.cluster_model = joblib.load(cluster_path) if cluster_path.exists() else None
        self.metrics: dict[str, Any] = (
            json.loads(STRUCTURED_METRICS_PATH.read_text(encoding="utf-8"))
            if STRUCTURED_METRICS_PATH.exists() else {}
        )
        self.daily = (
            pd.read_csv(DAILY_CSV, parse_dates=["date"]) if DAILY_CSV.exists() else pd.DataFrame()
        )
        self.cluster_profiles = (
            pd.read_csv(CLUSTER_PROFILES_PATH) if CLUSTER_PROFILES_PATH.exists() else pd.DataFrame()
        )
        self.simulated_note = SIMULATED_NOTE

    # -- Member 2: tabular classification ---------------------------------- #
    def predict_category(self, attributes: dict[str, Any]) -> dict[str, Any]:
        row = {col: attributes.get(col, np.nan) for col in TABULAR_FEATURES}
        frame = pd.DataFrame([row], columns=TABULAR_FEATURES)
        probabilities = self.tabular_model.predict_proba(frame)[0]
        classes = [str(c) for c in self.tabular_model.classes_]
        ranked = np.argsort(probabilities)[::-1]
        predicted = classes[int(ranked[0])]
        bin_name, guidance = SEGREGATION_GUIDANCE.get(
            predicted, ("Sorting bin", "Verify manually before sorting."))
        return {
            "predicted_category": predicted,
            "confidence": float(probabilities[ranked[0]]),
            "probabilities": [
                {"category": classes[int(i)], "probability": float(probabilities[int(i)])}
                for i in ranked
            ],
            "recommended_bin": bin_name,
            "guidance": guidance,
        }

    # -- Member 1: recursive next-7-days forecast -------------------------- #
    def forecast_next_days(self, area: str, days: int = 7) -> pd.DataFrame:
        """Recursively forecast ``days`` ahead from the latest history.

        Each predicted day is appended to the history so lag/rolling
        features for the following day use earlier predictions.  Weather,
        segregation, contamination and composition are carried forward from
        the last observed day (stated in the UI); calendar/holiday features
        are exact for the future dates.
        """
        if self.daily.empty:
            raise ValueError("Structured daily data not found; run train_structured.py.")
        history = self.daily[self.daily["area"] == area].sort_values("date").copy()
        if history.empty:
            raise ValueError(f"No structured history for area {area!r}.")
        history["date"] = pd.to_datetime(history["date"])
        rows = []
        for _ in range(days):
            last = history.iloc[-1]
            feature_frame = build_forecast_features(
                pd.concat([history, _placeholder_next_day(last)], ignore_index=True)
            )
            # The last feature row predicts the day after `last`.
            current = feature_frame.iloc[[-1]]
            prediction = float(max(self.forecast_model.predict(current[FORECAST_FEATURES])[0], 0.0))
            target_date = pd.Timestamp(last["date"]) + pd.Timedelta(days=1)
            rows.append({"date": target_date, "area": area,
                         "forecast_quantity_kg": round(prediction, 1)})
            new_row = last.copy()
            new_row["date"] = target_date
            new_row["waste_quantity_kg"] = prediction
            new_row["is_holiday_festival"] = int(is_holiday(pd.DatetimeIndex([target_date]))[0])
            history = pd.concat([history, new_row.to_frame().T], ignore_index=True)
            history["date"] = pd.to_datetime(history["date"])
            for col in history.columns:
                if col not in ("date", "area"):
                    history[col] = pd.to_numeric(history[col], errors="coerce")
        return pd.DataFrame(rows)


def _placeholder_next_day(last: pd.Series) -> pd.DataFrame:
    """Dummy t+1 row so build_forecast_features emits a row dated t.

    Its quantity is never used as a feature for predicting t+1 (features use
    days <= t); it only supplies the target column that gets dropped.
    """
    row = last.copy()
    row["date"] = pd.Timestamp(last["date"]) + pd.Timedelta(days=1)
    return row.to_frame().T
