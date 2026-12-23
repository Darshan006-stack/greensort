"""Smoke tests for GreenSort configuration and trained prediction bundle."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from src.config import BIN_MAP, CLASSES, GREEN_SCORE, MODEL_DIR, SAMPLE_DIR
from src.predict import GreenSortPredictor


class GreenSortTests(unittest.TestCase):
    def test_every_class_has_bin_and_score(self) -> None:
        self.assertEqual(set(CLASSES), set(BIN_MAP))
        self.assertEqual(set(CLASSES), set(GREEN_SCORE))
        self.assertTrue(all(0 <= score <= 100 for score in GREEN_SCORE.values()))

    def test_trained_predictor_on_sample(self) -> None:
        required = [
            MODEL_DIR / "waste_classifier.pkl",
            MODEL_DIR / "green_score_model.pkl",
            MODEL_DIR / "clustering_model.pkl",
        ]
        if not all(path.exists() for path in required):
            self.skipTest("Trained models are not present.")
        samples = sorted((SAMPLE_DIR / "demo").glob("*.jpg"))
        self.assertTrue(samples, "No demo sample images found.")
        with Image.open(samples[0]) as image:
            result = GreenSortPredictor().predict(image.convert("RGB"))
        self.assertIn(result["predicted_class"], CLASSES)
        self.assertGreaterEqual(result["confidence"], 0)
        self.assertLessEqual(result["confidence"], 1)
        self.assertGreaterEqual(result["green_score"], 0)
        self.assertLessEqual(result["green_score"], 100)
        self.assertEqual(len(result["top_predictions"]), 3)


if __name__ == "__main__":
    unittest.main()
