"""Duplicate-upload and possible multi-object safeguards.

These checks do not replace object detection. They prevent accidental
double-counting in a session and warn when different image regions strongly
disagree, which often indicates several waste items in one photo.
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from typing import Callable

from PIL import Image


def image_fingerprint(image: Image.Image) -> dict[str, str]:
    """Return exact SHA-256 and perceptual dHash fingerprints."""
    rgb = image.convert("RGB")
    buffer = BytesIO()
    rgb.save(buffer, format="PNG")
    sha256 = hashlib.sha256(buffer.getvalue()).hexdigest()

    small = rgb.convert("L").resize((9, 8))
    pixels = list(small.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return {"sha256": sha256, "dhash": f"{bits:016x}"}


def hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def find_duplicate(
    fingerprint: dict[str, str],
    previous: list[dict],
    near_threshold: int = 5,
) -> dict | None:
    """Find an exact or near-duplicate image already in the session log."""
    for item in previous:
        if item.get("image_sha256") == fingerprint["sha256"]:
            return {"type": "exact", "distance": 0, "item": item}
        old_hash = item.get("image_dhash")
        if old_hash:
            distance = hamming_distance(fingerprint["dhash"], str(old_hash))
            if distance <= near_threshold:
                return {"type": "near", "distance": distance, "item": item}
    return None


def analyse_regions(
    image: Image.Image,
    predict: Callable[[Image.Image], dict],
    confidence_threshold: float = 0.65,
    main_class: str | None = None,
) -> dict:
    """Check overlapping regions for strong class disagreement.

    A warning means "possible multi-item image; verify/crop", not a claim
    that objects have been detected or counted.
    """
    width, height = image.size
    boxes = {
        "top-left": (0, 0, int(width * 0.62), int(height * 0.62)),
        "top-right": (int(width * 0.38), 0, width, int(height * 0.62)),
        "bottom-left": (0, int(height * 0.38), int(width * 0.62), height),
        "bottom-right": (int(width * 0.38), int(height * 0.38), width, height),
        "centre": (
            int(width * 0.22),
            int(height * 0.22),
            int(width * 0.78),
            int(height * 0.78),
        ),
    }
    regions = []
    for name, box in boxes.items():
        result = predict(image.crop(box))
        regions.append(
            {
                "region": name,
                "predicted_class": result["predicted_class"],
                "confidence": float(result["confidence"]),
                "recommended_bin": result["recommended_bin"],
            }
        )
    confident = [r for r in regions if r["confidence"] >= confidence_threshold]
    confident_classes = sorted({r["predicted_class"] for r in confident})
    region_disagrees_with_main = bool(
        main_class
        and confident
        and sum(r["predicted_class"] != main_class for r in confident)
        >= max(2, len(confident) // 2)
    )
    return {
        "possible_multi_item": len(confident_classes) >= 2
        or region_disagrees_with_main,
        "region_disagrees_with_main": region_disagrees_with_main,
        "confident_classes": confident_classes,
        "regions": regions,
        "confidence_threshold": confidence_threshold,
    }
