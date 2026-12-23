"""Member 3: clustering waste-image embeddings."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE


def _pipeline(n_clusters: int, n_components: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)),
            (
                "kmeans",
                KMeans(
                    n_clusters=n_clusters,
                    n_init=20,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _profiles(
    labels: pd.DataFrame, clusters: np.ndarray
) -> tuple[pd.DataFrame, dict[str, str]]:
    frame = labels[["class_label", "bin_category", "green_score"]].copy()
    frame["cluster"] = clusters
    rows: list[dict[str, Any]] = []
    for cluster, group in frame.groupby("cluster"):
        material_share = group["class_label"].value_counts(normalize=True)
        bin_share = group["bin_category"].value_counts(normalize=True)
        rows.append(
            {
                "cluster": int(cluster),
                "images": int(len(group)),
                "share_percent": float(100 * len(group) / len(frame)),
                "dominant_material": str(material_share.index[0]),
                "dominant_material_percent": float(100 * material_share.iloc[0]),
                "dominant_bin_category": str(bin_share.index[0]),
                "dominant_bin_percent": float(100 * bin_share.iloc[0]),
                "mean_green_score": float(group["green_score"].mean()),
            }
        )
    profiles = pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)
    suggested = {
        str(int(row.cluster)): (
            f"Mostly {row.dominant_material} / {row.dominant_bin_category}"
        )
        for row in profiles.itertuples()
    }
    profiles["suggested_label"] = profiles["cluster"].map(
        lambda cluster: suggested[str(int(cluster))]
    )
    return profiles, suggested


def train_clustering_model(
    x_train: np.ndarray,
    x_test: np.ndarray,
    test_labels: pd.DataFrame,
    k_values: tuple[int, ...] = (4, 6, 8, 9, 10, 12),
) -> tuple[Pipeline, np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Choose k by train silhouette score; profile clusters on test labels."""
    n_components = min(50, x_train.shape[1], len(x_train) - 1)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = np.sort(
        rng.choice(len(x_train), size=min(2000, len(x_train)), replace=False)
    )
    candidate_scores: dict[str, float] = {}
    fitted: dict[int, Pipeline] = {}
    for k in k_values:
        model = _pipeline(k, n_components)
        train_clusters = model.fit_predict(x_train)
        pca_space = model.named_steps["pca"].transform(
            model.named_steps["scaler"].transform(x_train)
        )
        candidate_scores[str(k)] = float(
            silhouette_score(
                pca_space[sample_indices], train_clusters[sample_indices]
            )
        )
        fitted[k] = model

    selected_k = int(max(candidate_scores, key=candidate_scores.get))
    selected_model = fitted[selected_k]
    test_clusters = np.asarray(selected_model.predict(x_test), dtype=int)
    pca_test = selected_model.named_steps["pca"].transform(
        selected_model.named_steps["scaler"].transform(x_test)
    )
    profiles, suggested = _profiles(test_labels, test_clusters)
    metrics = {
        "selected_k": selected_k,
        "candidate_silhouette_scores": candidate_scores,
        "selected_silhouette_score": candidate_scores[str(selected_k)],
        "pca_components_used_for_clustering": int(n_components),
        "pca_explained_variance_ratio_first_two": [
            float(v)
            for v in selected_model.named_steps["pca"].explained_variance_ratio_[:2]
        ],
        "suggested_cluster_labels": suggested,
        "note": (
            "Material and bin labels were not clustering inputs; they were "
            "used only afterwards to interpret clusters."
        ),
    }
    return selected_model, test_clusters, pca_test[:, :2], profiles, metrics
