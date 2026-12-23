"""Evaluation charts for reports and presentation slides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_evaluation_plots(
    predictions: pd.DataFrame,
    classification_metrics: dict[str, Any],
    output_dir: str | Path,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        predictions["actual_green_score"],
        predictions["predicted_green_score"],
        s=16,
        alpha=0.55,
        color="#15803d",
    )
    ax.plot([0, 100], [0, 100], linestyle="--", color="#111827")
    ax.set_xlabel("Actual Green Score")
    ax.set_ylabel("Predicted Green Score")
    ax.set_title("Member 1: Green Score prediction")
    fig.tight_layout()
    path = output_dir / "green_score_actual_vs_predicted.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(path)

    labels = classification_metrics["labels"]
    matrix = np.asarray(classification_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=35, ha="left")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted material")
    ax.set_ylabel("Actual material")
    ax.set_title("Member 2: Waste classification confusion matrix")
    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if matrix[row, column] > threshold else "#111827",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = output_dir / "waste_confusion_matrix.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(path)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        predictions["pca1"],
        predictions["pca2"],
        c=predictions["cluster"],
        cmap="viridis",
        s=16,
        alpha=0.65,
    )
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Member 3: Waste-image clusters")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    path = output_dir / "waste_cluster_pca.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(path)
    return saved
