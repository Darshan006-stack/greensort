# GreenSort Evaluation Report

Team: Member 1 Bharath J · Member 2 Darshan CK · Member 3 Harshith Vignesh S · Member 4 Ajay Kumar S

## Problem and solution

GreenSort supports municipal waste segregation and planning. It identifies waste from images, classifies structured waste loads, forecasts collection demand, clusters waste streams/areas, recommends bins, and converts forecasts into truck/bin capacity plans.

Uniqueness: **identify → value → group → recommend → plan → record**. GreenSort does not stop at a label; it connects point-of-disposal segregation with municipal collection planning.

## Image module — RealWaste

- Dataset: RealWaste, 4,752 real landfill waste images, 9 classes.
- Split: 3,322 train / 716 validation / 714 test.
- Prepared labels: 4,752 rows × 6 columns, no missing values.
- Shared features: MobileNetV3-Small pretrained embeddings, 576 dimensions.

| Member | Model | Test result |
|---|---|---|
| Bharath J | HistGradientBoosting Green Score regression | MAE 11.10, R² 0.535 |
| Darshan CK | MLP waste-material classifier | Accuracy 85.2%, macro F1 0.853 |
| Harshith Vignesh S | Scaling + PCA + K-Means, k=6 | Silhouette 0.091 |
| Ajay Kumar S | Streamlit sorting app/dashboard | Upload/camera/sample, bin guidance, confidence warning |

Green Score is project-defined by material class, not a RealWaste label or measured environmental impact. Image clusters overlap because real waste is visually messy; silhouette is reported honestly instead of clustering accuracy.

## Structured municipal module — simulated prototype data

No structured municipal dataset was supplied, so this module uses clearly labelled simulated records: 5,848 daily area rows and 6,000 waste-load rows, with missing values injected for imputation. Metrics below describe simulated data only. A real supplied CSV with the same schema can replace the simulated files and retrain the same code.

| Member | Model | Test result |
|---|---|---|
| Bharath J | Ridge next-day demand forecast, time-aware split | MAE 2,130 kg, R² 0.899, MAPE 5.7% |
| Darshan CK | HistGradientBoosting tabular classifier | Accuracy 88.5%, macro F1 0.875 |
| Harshith Vignesh S | Area-month K-Means, k=6 | Silhouette 0.573 |
| Ajay Kumar S | Municipal planning tab | Structured classification, 7-day forecast, clusters, route/bin plan |

Missing values are handled inside sklearn pipelines fitted on training data only. Forecast lag/rolling features use only current/past days, preventing target leakage.

## Route and bin-capacity planning

Member 1's forecast is converted into planned load with a safety margin, required truck trips, required bins, truck utilisation, daily collection priority, and an all-area priority ranking. This closes the loop from prediction to operations: classify → forecast → cluster → plan collection.

## Limitations

- Structured metrics are simulated until real municipal records are supplied.
- RealWaste is single-label with no bounding boxes for multiple objects.
- Green Score is a decision-support estimate, not measured impact.
- Image clustering silhouette is low; clusters are exploratory.
- Dirty, wet, occluded, mixed, or contaminated waste remains difficult.

## Future work

Real municipal CSV integration, CNN fine-tuning with augmentation, contamination detection, multi-item YOLO/segmentation, area hotspot map, smart-bin/edge deployment, API/database, feedback learning, and drift monitoring.

## Duplicate-safe update
Exact duplicates found: 0. Near-duplicate groups: 60 covering 131 images; 27 groups originally leaked across splits. Duplicate-safe group split has 0 cross-split groups. App now blocks duplicate session entries using SHA-256/dHash and warns on possible multi-item images using five-region disagreement.
