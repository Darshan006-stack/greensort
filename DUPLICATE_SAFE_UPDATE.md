# Duplicate-safe GreenSort update

## Problems addressed

1. Same image uploaded repeatedly could double-count in Session dashboard.
2. Repeated/multiple objects in one image could produce one misleading overall label.
3. Near-duplicate images could leak across train/validation/test splits and make metrics optimistic.

## Implemented safeguards

### Duplicate upload prevention
- Every image receives SHA-256 exact fingerprint and 64-bit dHash perceptual fingerprint.
- Before adding to Session dashboard, app compares against previous session items.
- Exact duplicate or near-duplicate with dHash Hamming distance <= 5 triggers warning.
- Duplicate is blocked unless user confirms it is a different physical item.
- Fingerprints are stored in session log/CSV for audit.

### Possible multi-item warning
- App predicts five overlapping regions: four corners and centre.
- If at least two regions confidently predict different materials at >=65% confidence, app warns that image may contain multiple items.
- Region table shows each region's material, confidence, and bin.
- User is instructed to crop/photograph one item at a time or verify manually.
- This is a safeguard, not object detection/counting. YOLO/segmentation remains future work for true multi-item classification.

### Duplicate-safe dataset split
- `audit_duplicates.py` checks exact SHA-256 duplicates.
- Near-duplicate groups are formed using dHash distance <=3 or MobileNetV3 embedding cosine similarity >=0.95.
- Connected duplicate groups are assigned entirely to one split.
- Greedy stratified assignment targets 70/15/15 train/validation/test while preserving class balance as closely as possible.
- Outputs: `outputs/duplicate_audit.json`, `outputs/duplicate_audit_labels.csv`, `outputs/labels_duplicate_safe.csv`.
- Retrain with duplicate-safe labels before quoting final metrics.

## Human intervention
Human still verifies low-confidence, reject, duplicate-override, and possible multi-item cases. Model recommends; human makes final sorting and collection decisions.

## Duplicate-safe retraining result

Audit: 4,752 images, 0 exact duplicates, 60 near-duplicate groups covering 131 images, 27 groups originally leaked across splits, 0 groups leak in new split. New split: 3,322 train / 716 validation / 714 test.

Retrained image metrics:
- Member 1 HistGradientBoosting Green Score: MAE 11.10, R² 0.535.
- Member 2 MLP classification: accuracy 85.2%, macro F1 0.853.
- Member 3 PCA/K-Means: k=6, silhouette 0.091.

These replace the earlier split metrics only if the duplicate-safe update is approved for the main project. PPT, evaluation report, Q&A, and demo cue card must then be updated to the new metrics and k=6 clustering.
