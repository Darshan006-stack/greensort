"""Train all GreenSort models on RealWaste.

Examples
--------
    python train_pipeline.py --dataset-dir ../greensort-realwaste-dataset
    python train_pipeline.py --dataset-dir data/greensort-realwaste-dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASSES, MODEL_DIR, OUTPUT_DIR, PROJECT_ROOT, SAMPLE_DIR
from src.dataset import load_labels, split_labels
from src.evaluation import save_evaluation_plots
from src.features import extract_path_embeddings
from src.member1_regression import train_green_score_model
from src.member2_classification import train_waste_classifier
from src.member3_clustering import train_clustering_model


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _default_dataset_dir() -> Path:
    candidates = [
        PROJECT_ROOT / "data" / "greensort-realwaste-dataset",
        PROJECT_ROOT.parent / "greensort-realwaste-dataset",
        PROJECT_ROOT / "greensort-realwaste-dataset",
    ]
    for candidate in candidates:
        if (candidate / "labels.csv").exists():
            return candidate
    return candidates[1]


def _load_or_extract_embeddings(
    labels: pd.DataFrame, cache_path: Path
) -> np.ndarray:
    fingerprint = hashlib.sha256(
        "\n".join(labels["filepath"].astype(str)).encode("utf-8")
    ).hexdigest()
    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=True)
        if str(cache["fingerprint"]) == fingerprint:
            print(f"Using cached embeddings: {cache_path}")
            return cache["embeddings"].astype(np.float32)
    print("Extracting MobileNetV3 embeddings for all RealWaste images...")
    embeddings = extract_path_embeddings(labels["absolute_path"], batch_size=64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, embeddings=embeddings, fingerprint=np.array(fingerprint)
    )
    return embeddings


def _save_reference_examples(
    labels: pd.DataFrame,
    embeddings: np.ndarray,
    model_dir: Path,
    sample_dir: Path,
) -> None:
    """Save a small reference set so the app can show similar waste images."""
    reference_dir = sample_dir / "reference"
    if reference_dir.exists():
        shutil.rmtree(reference_dir)
    reference_dir.mkdir(parents=True, exist_ok=True)

    selected_indices: list[int] = []
    reference_files: list[str] = []
    reference_labels: list[str] = []
    train = labels[labels["split"] == "train"]
    for class_label in CLASSES:
        class_rows = train[train["class_label"] == class_label].head(10)
        for index, row in class_rows.iterrows():
            filename = f"{class_label.replace(' ', '_')}_{Path(row['filepath']).name}"
            destination = reference_dir / filename
            with Image.open(row["absolute_path"]) as image:
                image.convert("RGB").resize((160, 160)).save(
                    destination, "JPEG", quality=85
                )
            selected_indices.append(int(index))
            reference_files.append(f"samples/reference/{filename}")
            reference_labels.append(class_label)

    np.savez_compressed(
        model_dir / "reference_embeddings.npz",
        embeddings=embeddings[selected_indices],
        labels=np.array(reference_labels),
        files=np.array(reference_files),
    )

    # One clearly labelled test sample per class for the app demo.
    demo_dir = sample_dir / "demo"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    test = labels[labels["split"] == "test"]
    for class_label in CLASSES:
        row = test[test["class_label"] == class_label].iloc[0]
        destination = demo_dir / f"{class_label.replace(' ', '_')}.jpg"
        with Image.open(row["absolute_path"]) as image:
            image.convert("RGB").save(destination, "JPEG", quality=90)


def run_training(
    dataset_dir: str | Path,
    model_dir: str | Path = MODEL_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    sample_dir: str | Path = SAMPLE_DIR,
) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    sample_dir = Path(sample_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(dataset_dir).reset_index(drop=True)
    splits = split_labels(labels)
    print(labels.groupby(["split", "class_label"]).size().unstack(fill_value=0))

    embeddings = _load_or_extract_embeddings(
        labels, output_dir / "embedding_cache.npz"
    )
    split_indices = {
        split: labels.index[labels["split"] == split].to_numpy()
        for split in ("train", "validation", "test")
    }
    x = {split: embeddings[indices] for split, indices in split_indices.items()}
    y_class = {
        split: splits[split]["class_label"].to_numpy(dtype=str)
        for split in splits
    }
    y_score = {
        split: splits[split]["green_score"].to_numpy(dtype=float)
        for split in splits
    }

    print("\nMember 1: training Green Score predictive models...")
    regressor, predicted_scores, regression_metrics = train_green_score_model(
        x["train"],
        y_score["train"],
        x["validation"],
        y_score["validation"],
        x["test"],
        y_score["test"],
    )
    print(
        f"  {regression_metrics['selected_model']} | "
        f"MAE {regression_metrics['test_mae']:.2f} | "
        f"R2 {regression_metrics['test_r2']:.3f}"
    )

    print("\nMember 2: training waste-material classifier...")
    classifier, predicted_classes, probabilities, classification_metrics = (
        train_waste_classifier(
            x["train"],
            y_class["train"],
            x["validation"],
            y_class["validation"],
            x["test"],
            y_class["test"],
        )
    )
    print(
        f"  {classification_metrics['selected_model']} | "
        f"accuracy {classification_metrics['test_accuracy']:.3f} | "
        f"macro F1 {classification_metrics['test_macro_f1']:.3f}"
    )

    print("\nMember 3: clustering waste-image embeddings...")
    clustering, clusters, pca_coordinates, cluster_profiles, clustering_metrics = (
        train_clustering_model(x["train"], x["test"], splits["test"])
    )
    print(
        f"  k={clustering_metrics['selected_k']} | "
        f"silhouette {clustering_metrics['selected_silhouette_score']:.3f}"
    )

    test = splits["test"].copy()
    predictions = pd.DataFrame(
        {
            "filepath": test["filepath"].to_numpy(),
            "actual_class": y_class["test"],
            "predicted_class": predicted_classes,
            "confidence": probabilities.max(axis=1),
            "actual_bin_category": test["bin_category"].to_numpy(),
            "actual_green_score": y_score["test"],
            "predicted_green_score": predicted_scores,
            "cluster": clusters,
            "pca1": pca_coordinates[:, 0],
            "pca2": pca_coordinates[:, 1],
        }
    )
    for column, class_label in enumerate(CLASSES):
        predictions[f"prob_{class_label}"] = probabilities[:, column]
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    cluster_profiles.to_csv(output_dir / "cluster_profiles.csv", index=False)

    metrics: dict[str, Any] = {
        "dataset": "RealWaste",
        "dataset_source": "https://archive.ics.uci.edu/dataset/908/realwaste",
        "images_total": int(len(labels)),
        "images_train": int(len(splits["train"])),
        "images_validation": int(len(splits["validation"])),
        "images_test": int(len(splits["test"])),
        "classes": CLASSES,
        "classification_accuracy": classification_metrics["test_accuracy"],
        "classification_macro_f1": classification_metrics["test_macro_f1"],
        "green_score_mae": regression_metrics["test_mae"],
        "green_score_r2": regression_metrics["test_r2"],
        "clustering_silhouette": clustering_metrics[
            "selected_silhouette_score"
        ],
        "selected_models": {
            "member1_predictive": regression_metrics["selected_model"],
            "member2_classification": classification_metrics["selected_model"],
            "member3_clustering": f"kmeans_k_{clustering_metrics['selected_k']}",
            "feature_extractor": "MobileNetV3-Small ImageNet pretrained",
        },
        "member1_predictive": regression_metrics,
        "member2_classification": classification_metrics,
        "member3_clustering": clustering_metrics,
    }
    metrics = _json_safe(metrics)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (model_dir / "metadata.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    joblib.dump(classifier, model_dir / "waste_classifier.pkl")
    joblib.dump(regressor, model_dir / "green_score_model.pkl")
    joblib.dump(clustering, model_dir / "clustering_model.pkl")
    _save_reference_examples(labels, embeddings, model_dir, sample_dir)
    save_evaluation_plots(predictions, classification_metrics, output_dir)

    summary = f"""# GreenSort RealWaste run summary

- Dataset: **RealWaste** ({len(labels):,} images)
- Split: **{len(splits['train']):,} train / {len(splits['validation']):,} validation / {len(splits['test']):,} test**
- Member 1 selected model: **{regression_metrics['selected_model']}**
  - Green Score MAE: **{regression_metrics['test_mae']:.2f}**
  - Green Score R2: **{regression_metrics['test_r2']:.3f}**
- Member 2 selected model: **{classification_metrics['selected_model']}**
  - Accuracy: **{classification_metrics['test_accuracy']:.3f}**
  - Macro F1: **{classification_metrics['test_macro_f1']:.3f}**
- Member 3 selected clusters: **k = {clustering_metrics['selected_k']}**
  - Silhouette score: **{clustering_metrics['selected_silhouette_score']:.3f}**

Green Score is a project-defined recovery/composting target by material class.
"""
    (output_dir / "run_summary.md").write_text(summary, encoding="utf-8")
    print("\nDone. Models and outputs written to:")
    print(f"  {model_dir}")
    print(f"  {output_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        default=str(_default_dataset_dir()),
        help="Folder containing the prepared RealWaste labels.csv and split folders.",
    )
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(args.dataset_dir, args.model_dir, args.output_dir)
