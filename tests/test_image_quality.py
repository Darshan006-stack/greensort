"""Tests for duplicate and multi-item safeguards."""

from __future__ import annotations

import unittest

from PIL import Image

from src.image_quality import analyse_regions, find_duplicate, image_fingerprint


class ImageQualityTests(unittest.TestCase):
    def test_exact_and_near_duplicate_detection(self) -> None:
        image = Image.new("RGB", (80, 80), "white")
        for x in range(40):
            for y in range(80):
                image.putpixel((x, y), (0, 0, 0))
        fingerprint = image_fingerprint(image)
        previous = [
            {
                "image_sha256": fingerprint["sha256"],
                "image_dhash": fingerprint["dhash"],
                "material": "Paper",
            }
        ]
        duplicate = find_duplicate(fingerprint, previous)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate["type"], "exact")

    def test_region_disagreement_warns_multi_item(self) -> None:
        image = Image.new("RGB", (100, 100), "white")
        calls = iter(
            [
                ("Plastic", 0.9),
                ("Metal", 0.85),
                ("Plastic", 0.8),
                ("Metal", 0.75),
                ("Plastic", 0.7),
            ]
        )

        def predict(_image):
            label, confidence = next(calls)
            return {
                "predicted_class": label,
                "confidence": confidence,
                "recommended_bin": "Blue bin",
            }

        result = analyse_regions(image, predict)
        self.assertTrue(result["possible_multi_item"])
        self.assertEqual(result["confident_classes"], ["Metal", "Plastic"])


if __name__ == "__main__":
    unittest.main()
