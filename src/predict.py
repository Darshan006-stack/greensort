"""Single-image GreenSort prediction used by Member 4's Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image

from .config import ACTIONS, BIN_MAP, CLASSES, MODEL_DIR
from .features import extract_embeddings


class GreenSortPredictor:
    """Load trained Member 1-3 models and predict one waste image."""

    def __init__(self, model_dir: str | Path = MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        self.classifier = joblib.load(self.model_dir / "waste_classifier.pkl")
        self.regressor = joblib.load(self.model_dir / "green_score_model.pkl")
        self.clustering = joblib.load(self.model_dir / "clustering_model.pkl")
        metadata_path = self.model_dir / "metadata.json"
        self.metadata: dict[str, Any] = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )
        reference_path = self.model_dir / "reference_embeddings.npz"
        if reference_path.exists():
            reference = np.load(reference_path, allow_pickle=True)
            self.reference_embeddings = reference["embeddings"].astype(np.float32)
            self.reference_labels = [str(x) for x in reference["labels"]]
            self.reference_files = [str(x) for x in reference["files"]]
        else:
            self.reference_embeddings = np.empty((0, 576), dtype=np.float32)
            self.reference_labels = []
            self.reference_files = []

    def predict(self, image: Image.Image) -> dict[str, Any]:
        embedding = extract_embeddings([image])
        raw_probabilities = self.classifier.predict_proba(embedding)[0]
        probabilities = np.zeros(len(CLASSES), dtype=float)
        for column, label in enumerate(self.classifier.classes_):
            probabilities[CLASSES.index(str(label))] = raw_probabilities[column]

        ranked = np.argsort(probabilities)[::-1]
        predicted_class = CLASSES[int(ranked[0])]
        green_score = float(np.clip(self.regressor.predict(embedding)[0], 0, 100))
        cluster = int(self.clustering.predict(embedding)[0])
        pca_coordinates = self.clustering.named_steps["pca"].transform(
            self.clustering.named_steps["scaler"].transform(embedding)
        )[0, :2]
        bin_category, recommended_bin = BIN_MAP[predicted_class]

        similar: list[dict[str, Any]] = []
        if len(self.reference_embeddings):
            reference_norm = self.reference_embeddings / np.maximum(
                np.linalg.norm(self.reference_embeddings, axis=1, keepdims=True), 1e-9
            )
            query_norm = embedding[0] / max(np.linalg.norm(embedding[0]), 1e-9)
            similarities = reference_norm @ query_norm
            for index in np.argsort(similarities)[::-1][:6]:
                similar.append(
                    {
                        "label": self.reference_labels[int(index)],
                        "file": self.reference_files[int(index)],
                        "similarity": float(similarities[int(index)]),
                    }
                )

        return {
            "predicted_class": predicted_class,
            "confidence": float(probabilities[ranked[0]]),
            "top_predictions": [
                {
                    "class_label": CLASSES[int(index)],
                    "probability": float(probabilities[int(index)]),
                }
                for index in ranked[:3]
            ],
            "green_score": green_score,
            "cluster": cluster,
            "pca1": float(pca_coordinates[0]),
            "pca2": float(pca_coordinates[1]),
            "bin_category": bin_category,
            "recommended_bin": recommended_bin,
            "action": ACTIONS[predicted_class],
            "similar_examples": similar,
        }
