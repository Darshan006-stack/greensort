"""Shared GreenSort configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SAMPLE_DIR = PROJECT_ROOT / "samples"
RANDOM_STATE = 42

CLASSES = [
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
]

BIN_MAP = {
    "Cardboard": ("dry_recyclable", "Blue bin - dry recyclable"),
    "Food Organics": ("wet_organic", "Green bin - wet/organic"),
    "Glass": ("dry_recyclable", "Blue bin - dry recyclable"),
    "Metal": ("dry_recyclable", "Blue bin - dry recyclable"),
    "Miscellaneous Trash": ("reject", "Reject/manual check"),
    "Paper": ("dry_recyclable", "Blue bin - dry recyclable"),
    "Plastic": ("dry_recyclable", "Blue bin - dry recyclable"),
    "Textile Trash": ("dry_textile", "Dry waste - textile collection"),
    "Vegetation": ("wet_organic", "Green bin - wet/organic"),
}

# Project-defined decision-support target for Member 1. RealWaste does not
# supply this score; it represents expected recovery/composting value.
GREEN_SCORE = {
    "Cardboard": 85,
    "Food Organics": 90,
    "Glass": 90,
    "Metal": 95,
    "Miscellaneous Trash": 15,
    "Paper": 82,
    "Plastic": 65,
    "Textile Trash": 55,
    "Vegetation": 92,
}

ACTIONS = {
    "Cardboard": "Flatten it, keep it dry, and place it with dry recyclables.",
    "Food Organics": "Place it in the green wet-waste/compost bin.",
    "Glass": "Handle carefully and place it with dry recyclables.",
    "Metal": "Rinse if needed and place it with dry recyclables.",
    "Miscellaneous Trash": "Send it for manual checking; do not mix it with recyclables.",
    "Paper": "Keep it clean and dry, then place it with dry recyclables.",
    "Plastic": "Empty and rinse it, then place it with dry recyclables.",
    "Textile Trash": "Send it to textile collection/reuse where available.",
    "Vegetation": "Place it in the green wet-waste/compost bin.",
}
