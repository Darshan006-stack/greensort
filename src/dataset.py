"""RealWaste dataset loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import BIN_MAP, CLASSES, GREEN_SCORE


def load_labels(dataset_dir: str | Path) -> pd.DataFrame:
    """Load labels.csv and add absolute paths and Member 1's Green Score."""
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    labels_path = dataset_dir / "labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(
            f"labels.csv not found in {dataset_dir}. Extract the prepared "
            "greensort-realwaste-dataset.zip and pass its folder with --dataset-dir."
        )
    labels = pd.read_csv(labels_path)
    required = {"filepath", "split", "class_label"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"labels.csv is missing columns: {sorted(missing)}")
    unknown = sorted(set(labels["class_label"]) - set(CLASSES))
    if unknown:
        raise ValueError(f"Unknown RealWaste classes: {unknown}")

    labels = labels.copy()
    labels["absolute_path"] = labels["filepath"].map(lambda p: str(dataset_dir / p))
    labels["green_score"] = labels["class_label"].map(GREEN_SCORE).astype(float)
    labels["bin_category"] = labels["class_label"].map(lambda c: BIN_MAP[c][0])
    labels["recommended_bin"] = labels["class_label"].map(lambda c: BIN_MAP[c][1])
    missing_files = [p for p in labels["absolute_path"] if not Path(p).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} image files are missing; first: {missing_files[0]}"
        )
    return labels


def split_labels(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    splits = {
        split: labels[labels["split"] == split].reset_index(drop=True)
        for split in ("train", "validation", "test")
    }
    empty = [name for name, frame in splits.items() if frame.empty]
    if empty:
        raise ValueError(f"Empty dataset splits: {empty}")
    return splits
