# GreenSort team guide

## Shared story

GreenSort helps people and facilities sort waste correctly from a photo. It
predicts the material, recommends the bin, estimates a Green Score, and groups
similar waste patterns.

Dataset: **RealWaste**, 4,752 real landfill waste images in 9 classes.

Everyone should know:

- Train/validation/test split: 3,322 / 716 / 714 images.
- MobileNetV3-Small converts each image into a 576-dimensional embedding.
- Validation data selects models; test data is used for final reporting.
- Green Score is defined by the team by material class. RealWaste does not
  provide that target.
- The dataset is single-label and has no bounding boxes.

## Member 1: Predictive modelling

**File:** `src/member1_regression.py`

**Goal:** Predict Green Score from the image embedding.

**Study:** regression, MAE, RMSE, R², baseline models, Ridge, Random Forest,
gradient boosting, validation-based model selection, and target definition.

**Say:**

> Member 1 predicts a Green Score representing expected recovery or
> composting value. We compared a mean baseline, Ridge, Random Forest, and
> gradient boosting, selected by validation MAE, and evaluated on the test
> split.

**Judge question:** Where did Green Score come from?  
**Answer:** It is a transparent project-defined score by material class, not a
RealWaste label. It is decision support, not measured environmental impact.

## Member 2: Classification model

**File:** `src/member2_classification.py`

**Goal:** Classify cardboard, food organics, glass, metal, miscellaneous
trash, paper, plastic, textile trash, and vegetation.

**Study:** transfer learning, embeddings, logistic regression, MLP, Random
Forest, class imbalance, macro F1, precision/recall, and confusion matrix.

**Say:**

> Member 2 uses MobileNetV3 transfer-learning embeddings and compares
> classifier heads. We selected by validation macro F1 because the classes
> are imbalanced, then reported test accuracy, macro F1, and the confusion
> matrix.

## Member 3: Clustering model

**File:** `src/member3_clustering.py`

**Goal:** Discover groups of similar waste images without using labels.

**Study:** unsupervised learning, scaling, PCA, K-Means, silhouette score,
cluster profiling, and nearest-neighbour similarity.

**Say:**

> Member 3 clusters image embeddings with PCA and K-Means. Labels are not
> clustering inputs; we use them afterwards to see which materials and bin
> categories dominate each cluster.

**Judge question:** What is clustering accuracy?  
**Answer:** Clustering is unsupervised, so we report silhouette score and
cluster profiles instead of accuracy.

## Member 4: Overall application development

**File:** `app.py`

**Goal:** Integrate all models into one Streamlit application.

**Study:** Streamlit upload/camera input, session state, Plotly charts,
model loading, top-3 probabilities, confidence warnings, bin recommendation,
similar examples, and session dashboard.

**Say:**

> I integrated the three models into one application. A user uploads or
> photographs waste, sees the material and confidence, receives the correct
> bin and action, sees the Green Score and cluster, and can add the item to a
> session dashboard.

## Demo flow

1. Problem: incorrect waste segregation contaminates recyclables and sends
   recoverable material to landfill.
2. Dataset: RealWaste real landfill images, 9 classes.
3. Shared pipeline: MobileNetV3 embeddings.
4. Member 1: Green Score prediction and MAE.
5. Member 2: material classification, macro F1, confusion matrix.
6. Member 3: clusters, silhouette score, similar examples.
7. Member 4: live upload/sample demo, bin recommendation, dashboard.
8. Limitations: single-label images, no bounding boxes, low-confidence items
   need human checking.
9. Future scope: object detection for multiple items, conveyor-belt camera,
   bin-fill sensors, municipal dashboard, and local-language guidance.

## Structured municipal module (all members)

The official statement's structured-data tasks are now implemented in the
**Municipal planning** tab. Run: `python -m src.structured_data`, then
`python train_structured.py`, then `streamlit run app.py`.

**Everyone must say this honestly:** no structured municipal dataset was
supplied, so the structured module is trained on clearly labelled
**simulated prototype data** (fixed seed: 5,848 daily area rows + 6,000
waste-load rows, with a few percent missing values injected). Structured
metrics describe the simulated data, not real municipal records. A real
supplied CSV with the README schema replaces it and the same code retrains.

### Member 1 — Bharath J: structured forecasting

**Goal:** predict next-day waste quantity / collection demand per area.

**Say:**

> I forecast next-day collection demand per area from lag-1, lag-7 and
> rolling-mean quantities, calendar/holiday features, area, weather,
> segregation and composition. The split is time-aware - train to
> 2025-04-28, validation to 2025-08-12, test after that - so no future data
> leaks into training. I compared a naive same-weekday baseline, Ridge,
> Random Forest and HistGradientBoosting, selected Ridge by validation MAE,
> and got test MAE 2,130 kg, R2 0.899 on the simulated data, versus
> 3,360 kg MAE for the naive baseline.

**Judge question:** Why did Ridge beat the tree models?
**Answer:** Demand is mostly linear in recent lags, area size and calendar
effects in this prototype data; validation MAE decides, not model fashion.
On real data we would re-run the same comparison.

### Member 2 — Darshan CK: tabular classification

**Goal:** classify a waste load (organic/paper/plastic/glass/metal/
cardboard/textile/mixed_reject) from composition, weight, moisture,
contamination, density, source and collection characteristics.

**Say:**

> For tabular loads I use pipelines that impute missing values, one-hot
> encode source/collection method/area and scale where needed. I compared
> logistic regression, Random Forest and HistGradientBoosting with a
> stratified 64/16/20 split, selected by validation macro F1, and reached
> 88.5% test accuracy and 0.875 macro F1 on the simulated data, with
> per-class precision/recall reported.

**Judge question:** Is composition leaking the label?
**Answer:** No single column determines the category - distributions
overlap and some loads are mis-sorted, which is why accuracy is 88.5%, not
100%. The app also shows probabilities and guidance, not just a label.

### Member 3 — Harshith Vignesh S: area clustering

**Goal:** cluster 192 area-month waste-stream profiles (composition,
quantity per household, segregation, contamination, commercial share).

**Say:**

> I cluster area-month profiles with scaled features and K-Means, trying
> k=2 to 6 and selecting k=6 by silhouette (0.573 on simulated data). Each
> cluster gets a name and a targeted segregation recommendation - for
> example the organic-heavy, low-segregation cluster needs daily wet-waste
> collection plus door-to-door segregation awareness, while the commercial
> cluster needs bulk dry-recyclable pickup and audits.

**Judge question:** Why area-months, not individual loads?
**Answer:** Municipal planning decisions (routes, campaigns, capacity) are
made per area over time, so area-month profiles match the decision unit.

### Member 4 — Ajay Kumar S: Municipal planning integration

**Goal:** integrate structured classifier + forecast + clustering beside the
image flow, without breaking it.

**Say:**

> I added a Municipal planning tab: enter structured load attributes to get
> the predicted category, probabilities and segregation guidance; pick an
> area to see a recursive next-7-days collection-demand forecast; and view
> area-cluster profiles with recommendations. The tab is clearly labelled
> as simulated prototype data because no municipal dataset was supplied,
> and it degrades gracefully if the structured models are missing.

### Updated demo flow addition

After the image demo: open Municipal planning, classify one structured load,
show one area's 7-day forecast, show one cluster recommendation, then state
the simulated-data caveat and how a real supplied CSV replaces it.

Route/bin-capacity planning: Member 1 forecasts are converted into planned load, truck trips, bins required, utilisation, daily priority, and all-area collection ranking in the Municipal planning tab (`src/planning.py`).
