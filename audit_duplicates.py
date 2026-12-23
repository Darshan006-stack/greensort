"""Audit exact/near duplicates and create a duplicate-safe group split.

Near-duplicate groups are connected components formed by either:
- dHash Hamming distance <= 3, or
- MobileNetV3 embedding cosine similarity >= 0.95 (when cache is supplied).

All images in a group are assigned to the same train/validation/test split,
preventing near-identical scenes leaking across splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image



class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_group_split(labels: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Greedy stratified group assignment targeting 70/15/15 by class."""
    rng = np.random.default_rng(seed)
    targets = {"train": 0.70, "validation": 0.15, "test": 0.15}
    classes = sorted(labels["class_label"].unique())
    desired = {
        split: {
            cls: targets[split] * float((labels["class_label"] == cls).sum())
            for cls in classes
        }
        for split in targets
    }
    counts = {split: {cls: 0 for cls in classes} for split in targets}
    groups = []
    for group_id, group in labels.groupby("duplicate_group"):
        groups.append((group_id, group))
    # Largest groups first; deterministic shuffle breaks ties.
    order = rng.permutation(len(groups))
    groups = [groups[i] for i in order]
    groups.sort(key=lambda item: len(item[1]), reverse=True)

    assignment: dict[object, str] = {}
    for group_id, group in groups:
        group_counts = group["class_label"].value_counts().to_dict()
        # Choose the split with the largest remaining class deficit.
        # This fills train to ~70% before validation/test reach their targets.
        best_split, best_score = None, None
        for split in targets:
            score = 0.0
            total_weight = 0.0
            for cls, group_count in group_counts.items():
                deficit_ratio = (
                    desired[split][cls] - counts[split][cls]
                ) / max(desired[split][cls], 1)
                score += group_count * deficit_ratio
                total_weight += group_count
            score /= max(total_weight, 1)
            if best_score is None or score > best_score:
                best_split, best_score = split, score
        assignment[group_id] = str(best_split)
        for cls, count in group_counts.items():
            counts[str(best_split)][cls] += int(count)
    result = labels.copy()
    result["original_split"] = result["split"]
    result["split"] = result["duplicate_group"].map(assignment)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--embedding-cache")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(dataset_dir / "labels.csv").reset_index(drop=True)

    fingerprints = []
    for path in labels["filepath"]:
        full_path = dataset_dir / path
        sha256 = hashlib.sha256(full_path.read_bytes()).hexdigest()
        with Image.open(full_path) as image:
            small = image.convert("L").resize((9, 8))
            pixels = list(small.getdata())
        bits = 0
        for row in range(8):
            for col in range(8):
                bits = (bits << 1) | int(
                    pixels[row * 9 + col] > pixels[row * 9 + col + 1]
                )
        fingerprints.append({"sha256": sha256, "dhash": f"{bits:016x}"})
    labels["image_sha256"] = [item["sha256"] for item in fingerprints]
    labels["image_dhash"] = [item["dhash"] for item in fingerprints]

    uf = UnionFind(len(labels))
    hashes = np.array([int(item["dhash"], 16) for item in fingerprints], dtype=np.uint64)
    dhash_pairs = 0
    for i in range(len(labels)):
        distances = np.bitwise_count(hashes[i] ^ hashes[i + 1 :])
        for offset in np.where(distances <= 3)[0]:
            uf.union(i, i + 1 + int(offset))
            dhash_pairs += 1

    embedding_pairs = 0
    if args.embedding_cache:
        cache = np.load(args.embedding_cache, allow_pickle=True)
        embeddings = cache["embeddings"].astype(np.float64)
        if len(embeddings) != len(labels):
            raise ValueError("Embedding cache row count does not match labels.csv")
        embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-9)
        for start in range(0, len(labels), 512):
            similarities = embeddings[start : start + 512] @ embeddings.T
            for local_i in range(similarities.shape[0]):
                i = start + local_i
                for j in np.where(similarities[local_i, i + 1 :] >= 0.95)[0]:
                    uf.union(i, i + 1 + int(j))
                    embedding_pairs += 1

    roots = [uf.find(i) for i in range(len(labels))]
    root_to_group = {root: index for index, root in enumerate(sorted(set(roots)))}
    labels["duplicate_group"] = [root_to_group[root] for root in roots]

    exact_duplicates = int(labels.duplicated("image_sha256").sum())
    group_sizes = labels.groupby("duplicate_group").size()
    multi_groups = group_sizes[group_sizes > 1]
    original_cross_split_groups = int(
        labels.groupby("duplicate_group")["split"].nunique().gt(1).sum()
    )

    cleaned = assign_group_split(labels)
    new_cross_split_groups = int(
        cleaned.groupby("duplicate_group")["split"].nunique().gt(1).sum()
    )
    cleaned.to_csv(output_dir / "labels_duplicate_safe.csv", index=False)
    labels.to_csv(output_dir / "duplicate_audit_labels.csv", index=False)

    report = {
        "images": int(len(labels)),
        "exact_duplicate_images": exact_duplicates,
        "dhash_pairs_distance_le_3": int(dhash_pairs),
        "embedding_pairs_cosine_ge_0_95": int(embedding_pairs),
        "duplicate_groups_total": int(labels["duplicate_group"].nunique()),
        "multi_image_groups": int(len(multi_groups)),
        "images_in_multi_image_groups": int(multi_groups.sum()),
        "largest_group": int(group_sizes.max()),
        "original_cross_split_groups": original_cross_split_groups,
        "new_cross_split_groups": new_cross_split_groups,
        "original_split_counts": labels["split"].value_counts().to_dict(),
        "new_split_counts": cleaned["split"].value_counts().to_dict(),
        "new_split_by_class": cleaned.groupby(["split", "class_label"]).size().unstack(fill_value=0).to_dict(),
        "method": "Exact SHA-256 audit; near-duplicate groups from dHash<=3 or embedding cosine>=0.95; whole groups assigned to one split with stratified greedy 70/15/15 target.",
    }
    (output_dir / "duplicate_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
