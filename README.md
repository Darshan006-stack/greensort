# GreenSort — RealWaste application

GreenSort is an AI waste-sorting application built on the **RealWaste**
dataset. A user uploads or photographs a waste item and the application:

1. Predicts a **Green Score** for recovery/composting value.
2. Classifies the **waste material**.
3. Assigns the item to a **waste-pattern cluster** and finds similar examples.
4. Recommends the correct **bin** and records sorted items in a dashboard.

## Classes and bins

| Material | Bin category |
|---|---|
| Food Organics | Green bin — wet/organic |
| Vegetation | Green bin — wet/organic |
| Cardboard | Blue bin — dry recyclable |
| Paper | Blue bin — dry recyclable |
| Plastic | Blue bin — dry recyclable |
| Glass | Blue bin — dry recyclable |
| Metal | Blue bin — dry recyclable |
| Textile Trash | Dry waste — textile collection |
| Miscellaneous Trash | Reject/manual check |

## Team responsibilities

| Member | Work | Main file |
|---|---|---|
| Member 1 | Predictive modelling: Green Score regression | `src/member1_regression.py` |
| Member 2 | Classification: 9-class waste-material classifier | `src/member2_classification.py` |
| Member 3 | Clustering: PCA + K-Means on image embeddings | `src/member3_clustering.py` |
| Member 4 | Overall Streamlit application and dashboard | `app.py` |

All members share `src/features.py`, which uses an ImageNet-pretrained
MobileNetV3-Small network as an image feature extractor. Each image becomes a
576-dimensional embedding used by Members 1–3.

## Run the trained application

The packaged project includes trained models, evaluation outputs, sample
images, and reference examples.

```bash
cd greensort-realwaste-app
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install CPU PyTorch first, then the remaining requirements:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit, normally
`http://localhost:8501`.

The first run may download the pretrained MobileNetV3 weights.

## Retrain on RealWaste

Extract the prepared dataset zip so that this folder exists:

```text
greensort-realwaste-dataset/
├── train/
├── validation/
├── test/
├── labels.csv
└── class_counts.csv
```

Then run:

```bash
python train_pipeline.py --dataset-dir ../greensort-realwaste-dataset
streamlit run app.py
```

Training:

- Extracts MobileNetV3 embeddings for 4,752 images.
- Trains Member 1 regression candidates and selects by validation MAE.
- Trains Member 2 classifier candidates and selects by validation macro F1.
- Trains Member 3 PCA + K-Means and selects `k` by silhouette score.
- Evaluates final models on the untouched test split.
- Saves models, metrics, predictions, plots, samples, and reference examples.

## Modelling details

### Member 1: Predictive modelling

Target: **Green Score**, a project-defined 0–100 recovery/composting value by
material class. RealWaste does not supply this target, so the team must state
that clearly during the presentation.

Candidates: mean baseline, Ridge, Random Forest, and Histogram Gradient
Boosting. Metrics: MAE, RMSE, and R².

### Member 2: Classification

Target: one of 9 waste-material classes.

Candidates: logistic regression, MLP, and Random Forest on MobileNetV3
embeddings. Metrics: accuracy, macro precision, macro recall, macro F1,
per-class report, and confusion matrix.

### Member 3: Clustering

Input: MobileNetV3 embeddings without material labels. Features are scaled,
reduced with PCA, and clustered with K-Means. Material and bin labels are used
only afterwards to interpret clusters. Metric: silhouette score.

### Member 4: Application

Streamlit features:

- Upload, camera, or sample-image input
- Predicted material and top-3 probabilities
- Recommended bin and sorting action
- Green Score gauge
- Cluster assignment
- Similar reference waste images
- Session dashboard with material/bin counts and CSV download
- Model-performance and cluster-profile views

## Project structure

```text
greensort-realwaste-app/
├── app.py
├── train_pipeline.py
├── requirements.txt
├── README.md
├── TEAM_GUIDE.md
├── notebooks/
│   ├── 01_member1_predictive.ipynb
│   ├── 02_member2_classification.ipynb
│   └── 03_member3_clustering.ipynb
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── features.py
│   ├── member1_regression.py
│   ├── member2_classification.py
│   ├── member3_clustering.py
│   ├── evaluation.py
│   └── predict.py
├── models/
├── outputs/
├── samples/
└── tests/
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Dataset source and licence

- Dataset: RealWaste
- Official page: https://archive.ics.uci.edu/dataset/908/realwaste
- DOI: https://doi.org/10.24432/C5SS4G
- Licence stated in the dataset README: CC BY-NC-SA 4.0

Citation:

> Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste [Dataset]. UCI
> Machine Learning Repository. https://doi.org/10.24432/C5SS4G

## Structured municipal module (official problem statement)

The official GreenSort statement also requires structured-data work:
forecasting waste quantity/collection demand, classifying waste category
from attributes, clustering waste streams/collection areas, and integrating
all three into the dashboard. That module lives alongside the image app:

| Member | Structured task | Main files |
|---|---|---|
| Member 1 (Bharath J) | Next-day collection-demand forecast per area | `train_structured.py`, `src/structured_predict.py` |
| Member 2 (Darshan CK) | Tabular waste-category classification | `train_structured.py` |
| Member 3 (Harshith Vignesh S) | Area-month waste-stream clustering | `train_structured.py` |
| Member 4 (Ajay Kumar S) | Municipal planning tab integration | `app.py`, `src/structured_predict.py` |

> **Simulated prototype data - honesty note.** No structured municipal
> dataset was supplied with this project. `src/structured_data.py` generates
> a clearly labelled **simulated** dataset (fixed seed): 5,848 daily
> area-collection rows (8 areas x 2024-01-01 to 2025-12-31, 19 columns) and
> 6,000 waste-load batch rows (20 columns), with a small percentage of
> missing values injected so imputation is real work. These are **not real
> municipal records**, and every structured metric below describes the
> simulated data only. A real supplied CSV with the same schema replaces the
> simulated files (see below) and the same code retrains on it.

```bash
python -m src.structured_data   # (re)generate the simulated CSVs
python train_structured.py      # train Members 1-3 structured models
streamlit run app.py            # Municipal planning tab
```

Results on the simulated data (full detail:
`outputs/structured_evaluation_report.md`, machine-readable:
`outputs/structured_metrics.json`):

- **Member 1 forecasting:** next-day `waste_quantity_kg` per area from
  lag-1/lag-7/rolling means, calendar, area, weather, segregation and
  composition. Time-aware split (train target dates 2024-01-29 to
  2025-04-28, validation to 2025-08-12, test 2025-08-13 to 2025-12-31).
  Compared naive lag-7 baseline, Ridge, Random Forest and HistGradientBoosting;
  Ridge selected by validation MAE. Test MAE 2,130 kg, RMSE 2,783 kg,
  R2 0.899, MAPE 5.72% (naive baseline test MAE 3,360 kg).
- **Member 2 tabular classification:** organic/paper/plastic/glass/metal/
  cardboard/textile/mixed_reject from composition, weight, moisture,
  contamination, density, source and collection characteristics. Stratified
  64/16/20 split; Logistic Regression vs Random Forest vs
  HistGradientBoosting, selected by validation macro F1
  (HistGradientBoosting). Test accuracy 88.5%, macro F1 0.875, with per-class
  precision/recall/F1 in `outputs/structured_per_class_report.csv`.
- **Member 3 clustering:** 192 area-month profiles (composition, quantity
  per household, segregation, contamination, commercial share), scaled,
  K-Means k=2..6 by silhouette, selected k=6 (silhouette 0.573). Cluster
  names, profiles and targeted segregation recommendations are in
  `outputs/structured_cluster_profiles.csv`.
- **Member 4 integration:** the **Municipal planning** tab takes structured
  attributes and shows predicted category + probabilities + segregation
  guidance, a recursive next-7-days forecast per area, and cluster insights.
  The image-upload flow is unchanged.

All preprocessing (median/most-frequent imputation, one-hot encoding,
scaling) lives inside sklearn Pipelines fitted on training data only, and
forecast lag/rolling features use only current/past days, so there is no
target leakage. Models are saved under `models/structured/`; charts under
`outputs/structured_*.png`.

### Replacing the simulated data with a real supplied dataset

Save supplied records with these exact column names, then rerun
`python train_structured.py` and restart the app:

- `data/structured/daily_area_collections.csv`: `date, area, population,
  households, commercial_share_pct, is_holiday_festival, rainfall_mm,
  temperature_c, segregation_rate_pct, contamination_rate_pct,
  organic_share_pct, paper_share_pct, plastic_share_pct, glass_share_pct,
  metal_share_pct, cardboard_share_pct, textile_share_pct, other_share_pct,
  waste_quantity_kg`
- `data/structured/waste_load_batches.csv`: `batch_id, date, area, source,
  collection_method, collection_frequency_per_week, weight_kg, moisture_pct,
  contamination_pct, bulk_density_kg_m3, volume_m3,` the same composition
  share columns, `waste_category`

Once real data is in, remove/update the simulated-data captions in the app
and this README.

## Limitations

- RealWaste is single-label: it does not locate several waste objects in one
  image with bounding boxes.
- Images come from a landfill reception environment, so performance may vary
  for clean household photos or conveyor-belt images.
- Low-confidence and miscellaneous-trash predictions should be checked by a
  person.
- Green Score is a decision-support estimate defined by the team, not a
  measured environmental-impact value.
- The structured municipal module is trained on simulated prototype data
  (no structured municipal dataset was supplied); its metrics must not be
  quoted as real municipal performance.

Route/bin-capacity planning: Member 1 forecasts are converted into planned load, truck trips, bins required, utilisation, daily priority, and all-area collection ranking in the Municipal planning tab (`src/planning.py`).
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

## Updated frontend UI
GreenSort now uses a unique eco-command-centre interface: deep-forest gradient, lime/mint accents, orbital hero, five-step workflow cards, KPI cards, team sidebar, custom tabs/buttons/cards, and dark Plotly charts. See `UI_GUIDE.md`.
