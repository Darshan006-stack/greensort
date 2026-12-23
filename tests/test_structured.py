"""Tests for the structured municipal module (simulated prototype data)."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from src.config import OUTPUT_DIR
from src.structured_data import (
    BATCH_COLUMNS,
    BATCH_CSV,
    CATEGORIES,
    COMPOSITION_COLUMNS,
    DAILY_COLUMNS,
    DAILY_CSV,
)
from src.structured_predict import (
    SEGREGATION_GUIDANCE,
    StructuredPredictor,
    build_forecast_features,
    structured_models_available,
)
from train_structured import time_split


class StructuredDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DAILY_CSV.exists() or not BATCH_CSV.exists():
            raise unittest.SkipTest("Structured CSVs not generated.")
        cls.daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
        cls.batches = pd.read_csv(BATCH_CSV, parse_dates=["date"])

    def test_daily_schema(self) -> None:
        self.assertEqual(list(self.daily.columns), DAILY_COLUMNS)
        self.assertEqual(self.daily["area"].nunique(), 8)
        self.assertTrue((self.daily["waste_quantity_kg"] > 0).all())
        composition_sum = self.daily[COMPOSITION_COLUMNS].sum(axis=1)
        self.assertTrue(((composition_sum - 100).abs() < 0.5).all())

    def test_batch_schema_and_categories(self) -> None:
        self.assertEqual(list(self.batches.columns), BATCH_COLUMNS)
        self.assertEqual(set(self.batches["waste_category"]), set(CATEGORIES))
        composition_sum = self.batches[COMPOSITION_COLUMNS].sum(axis=1)
        self.assertTrue(((composition_sum - 100).abs() < 0.5).all())

    def test_missing_values_present_for_imputation(self) -> None:
        self.assertGreater(self.daily.isna().sum().sum(), 0)
        self.assertGreater(self.batches.isna().sum().sum(), 0)
        # Targets/labels themselves are never missing.
        self.assertFalse(self.daily["waste_quantity_kg"].isna().any())
        self.assertFalse(self.batches["waste_category"].isna().any())

    def test_time_split_has_no_leakage(self) -> None:
        features = build_forecast_features(self.daily)
        train, validation, test, _ = time_split(features)
        self.assertLess(train["target_date"].max(), validation["target_date"].min())
        self.assertLess(validation["target_date"].max(), test["target_date"].min())
        # Lag features only use current/past days: lag_1 is today's quantity.
        merged = features.merge(
            self.daily[["date", "area", "waste_quantity_kg"]],
            on=["date", "area"], suffixes=("", "_same_day"))
        self.assertTrue((merged["lag_1_kg"] == merged["waste_quantity_kg"]).all())

    def test_guidance_covers_every_category(self) -> None:
        self.assertEqual(set(SEGREGATION_GUIDANCE), set(CATEGORIES))


class StructuredModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not structured_models_available():
            raise unittest.SkipTest("Structured models not trained.")
        cls.predictor = StructuredPredictor()

    def test_metrics_file_marks_simulated_data(self) -> None:
        metrics = json.loads(
            (OUTPUT_DIR / "structured_metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(metrics["simulated_data"])
        self.assertIn("member1_forecast", metrics)
        self.assertIn("member2_tabular", metrics)
        self.assertIn("member3_clustering", metrics)

    def test_predict_category_returns_valid_result(self) -> None:
        result = self.predictor.predict_category({
            "organic_share_pct": 55, "paper_share_pct": 8, "plastic_share_pct": 12,
            "glass_share_pct": 3, "metal_share_pct": 2, "cardboard_share_pct": 7,
            "textile_share_pct": 4, "other_share_pct": 9,
            "weight_kg": 300, "moisture_pct": 58, "contamination_pct": 12,
            "bulk_density_kg_m3": 500, "volume_m3": 0.6,
            "area": "Central Market", "source": "market",
            "collection_method": "door_to_door", "collection_frequency_per_week": 7,
        })
        self.assertIn(result["predicted_category"], CATEGORIES)
        self.assertGreaterEqual(result["confidence"], 0)
        self.assertLessEqual(result["confidence"], 1)
        self.assertAlmostEqual(
            sum(p["probability"] for p in result["probabilities"]), 1.0, places=5)
        self.assertTrue(result["recommended_bin"])
        self.assertTrue(result["guidance"])

    def test_forecast_next_seven_days(self) -> None:
        forecast = self.predictor.forecast_next_days("Central Market", days=7)
        self.assertEqual(len(forecast), 7)
        self.assertTrue((forecast["forecast_quantity_kg"] > 0).all())
        dates = pd.to_datetime(forecast["date"])
        self.assertTrue((dates.diff().dropna() == pd.Timedelta(days=1)).all())


if __name__ == "__main__":
    unittest.main()
