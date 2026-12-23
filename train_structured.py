"""Train the structured municipal module (Members 1-3 structured tasks).

SIMULATED DATA: no structured municipal dataset was supplied, so this trains
on the clearly labelled simulated prototype CSVs from
``src/structured_data.py``.  All metrics below are on simulated data, not real
municipal records.  Replace the CSVs in ``data/structured/`` with a real
supplied dataset of the same schema and rerun to retrain.

Run:
    python -m src.structured_data   # (re)generate simulated CSVs
    python train_structured.py      # train + evaluate + write outputs
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import OUTPUT_DIR, RANDOM_STATE
from src.structured_data import (
    BATCH_CSV,
    CATEGORIES,
    COMPOSITION_COLUMNS,
    DAILY_CSV,
    SIMULATED_NOTE,
    generate_all,
    missing_summary,
)
from src.structured_predict import (
    CLUSTER_FEATURES,
    FORECAST_CATEGORICAL_FEATURES,
    FORECAST_FEATURES,
    FORECAST_NUMERIC_FEATURES,
    STRUCTURED_MODEL_DIR,
    TABULAR_CATEGORICAL_FEATURES,
    TABULAR_FEATURES,
    TABULAR_NUMERIC_FEATURES,
    build_forecast_features,
)


def _preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    numeric_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numeric),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ]
    )


def _regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae_kg": float(mean_absolute_error(y_true, y_pred)),
        "rmse_kg": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1.0)) * 100),
    }


# --------------------------------------------------------------------------- #
# Member 1: next-day waste quantity / collection-demand forecasting          #
# --------------------------------------------------------------------------- #
def time_split(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Time-aware split by target date: first 65% train, next 15% validation,
    last 20% test.  No shuffling, so no future information leaks into train."""
    dates = np.sort(features["target_date"].unique())
    n = len(dates)
    train_end, val_end = dates[int(n * 0.65) - 1], dates[int(n * 0.80) - 1]
    train = features[features["target_date"] <= train_end]
    val = features[(features["target_date"] > train_end) & (features["target_date"] <= val_end)]
    test = features[features["target_date"] > val_end]
    info = {
        "train_target_dates": [str(pd.Timestamp(train["target_date"].min()).date()),
                               str(pd.Timestamp(train["target_date"].max()).date())],
        "validation_target_dates": [str(pd.Timestamp(val["target_date"].min()).date()),
                                    str(pd.Timestamp(val["target_date"].max()).date())],
        "test_target_dates": [str(pd.Timestamp(test["target_date"].min()).date()),
                              str(pd.Timestamp(test["target_date"].max()).date())],
        "train_rows": int(len(train)), "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
    }
    assert train["target_date"].max() < val["target_date"].min() < test["target_date"].min() \
        or (train["target_date"].max() < val["target_date"].min()
            and val["target_date"].max() < test["target_date"].min()), "time split leakage"
    return train, val, test, info


def _forecast_candidates() -> dict[str, Pipeline]:
    def make(model, scale=False):
        return Pipeline([
            ("prep", _preprocessor(FORECAST_NUMERIC_FEATURES, FORECAST_CATEGORICAL_FEATURES, scale)),
            ("model", model),
        ])
    return {
        "Ridge": make(Ridge(alpha=10.0), scale=True),
        "RandomForest": make(RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE)),
        "HistGradientBoosting": make(HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=RANDOM_STATE)),
    }


def train_forecast(daily: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    features = build_forecast_features(daily)
    train, val, test, split_info = time_split(features)
    results: dict[str, dict] = {}

    # Naive baseline: same weekday last week (lag_7).  No fitting involved.
    results["NaiveLag7Baseline"] = {
        "validation": _regression_metrics(val["target_quantity_kg"], val["lag_7_kg"]),
        "test": _regression_metrics(test["target_quantity_kg"], test["lag_7_kg"]),
    }
    fitted = {}
    for name, model in _forecast_candidates().items():
        model.fit(train[FORECAST_FEATURES], train["target_quantity_kg"])
        fitted[name] = model
        results[name] = {
            "validation": _regression_metrics(
                val["target_quantity_kg"], model.predict(val[FORECAST_FEATURES])),
            "test": _regression_metrics(
                test["target_quantity_kg"], model.predict(test[FORECAST_FEATURES])),
        }
    # Select by validation MAE only (test is reported, never used to select).
    selected = min(results, key=lambda n: results[n]["validation"]["mae_kg"])
    if selected == "NaiveLag7Baseline":  # keep an ML model for the app regardless
        selected_ml = min((n for n in results if n != "NaiveLag7Baseline"),
                          key=lambda n: results[n]["validation"]["mae_kg"])
    else:
        selected_ml = selected
    # Refit the selected ML model on train+validation; test stays untouched.
    final_model = _forecast_candidates()[selected_ml]
    train_val = pd.concat([train, val], ignore_index=True)
    final_model.fit(train_val[FORECAST_FEATURES], train_val["target_quantity_kg"])
    test_pred = final_model.predict(test[FORECAST_FEATURES])
    final_test = _regression_metrics(test["target_quantity_kg"], test_pred)

    STRUCTURED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, STRUCTURED_MODEL_DIR / "forecast_model.joblib")
    predictions = test[["target_date", "area", "target_quantity_kg"]].copy()
    predictions.columns = ["date", "area", "actual_quantity_kg"]
    predictions["predicted_quantity_kg"] = np.round(test_pred, 1)
    predictions.to_csv(OUTPUT_DIR / "structured_forecast_test_predictions.csv", index=False)
    _plot_forecast(predictions)

    info = {
        "task": "Predict next-day waste_quantity_kg (collection demand) per area "
                "from features known at end of the current day.",
        "split": split_info,
        "candidates": results,
        "selected_by_validation_mae": selected,
        "app_model": selected_ml,
        "app_model_refit_on": "train+validation",
        "app_model_test_metrics": final_test,
    }
    return info, predictions


def _plot_forecast(predictions: pd.DataFrame) -> None:
    daily_total = predictions.groupby("date")[["actual_quantity_kg", "predicted_quantity_kg"]].sum()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(daily_total.index, daily_total["actual_quantity_kg"] / 1000, label="Actual", lw=1.6)
    ax.plot(daily_total.index, daily_total["predicted_quantity_kg"] / 1000, label="Predicted", lw=1.6)
    ax.set_ylabel("Total waste (tonnes/day, all areas)")
    ax.set_title("Member 1 structured forecast: actual vs predicted (test period, simulated data)")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "structured_forecast_actual_vs_predicted.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Member 2: tabular waste-category classification                            #
# --------------------------------------------------------------------------- #
def _tabular_candidates() -> dict[str, Pipeline]:
    def make(model, scale=False):
        return Pipeline([
            ("prep", _preprocessor(TABULAR_NUMERIC_FEATURES, TABULAR_CATEGORICAL_FEATURES, scale)),
            ("model", model),
        ])
    return {
        "LogisticRegression": make(LogisticRegression(
            max_iter=1000, class_weight="balanced", alpha=1.0), scale=True),
        "RandomForest": make(RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)),
        "HistGradientBoosting": make(HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.07, max_leaf_nodes=15, random_state=RANDOM_STATE)),
    }


def train_tabular(batches: pd.DataFrame) -> dict:
    X, y = batches[TABULAR_FEATURES], batches["waste_category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train, random_state=RANDOM_STATE)
    results = {}
    for name, model in _tabular_candidates().items():
        model.fit(X_train, y_train)
        results[name] = {
            "validation_accuracy": float(accuracy_score(y_val, model.predict(X_val))),
            "validation_macro_f1": float(f1_score(y_val, model.predict(X_val), average="macro")),
        }
    selected = max(results, key=lambda n: results[n]["validation_macro_f1"])
    final_model = _tabular_candidates()[selected]
    final_model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    test_pred = final_model.predict(X_test)
    report = classification_report(y_test, test_pred, labels=CATEGORIES,
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.loc[CATEGORIES,
                                           ["precision", "recall", "f1-score", "support"]]
    per_class.index.name = "category"
    per_class.round(4).to_csv(OUTPUT_DIR / "structured_per_class_report.csv")

    fig, ax = plt.subplots(figsize=(8.5, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_pred, labels=CATEGORIES, xticks_rotation=40, ax=ax, colorbar=False)
    ax.set_title("Member 2 tabular classifier confusion matrix (test, simulated data)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "structured_tabular_confusion_matrix.png", dpi=150)
    plt.close(fig)

    joblib.dump(final_model, STRUCTURED_MODEL_DIR / "tabular_classifier.joblib")
    return {
        "task": "Classify waste-load category from structured attributes "
                "(composition, weight, moisture, source, collection characteristics).",
        "split_rows": {"train": int(len(X_train)), "validation": int(len(X_val)),
                       "test": int(len(X_test))},
        "split": "stratified 64/16/20 train/validation/test",
        "candidates_validation": results,
        "selected_by_validation_macro_f1": selected,
        "app_model_refit_on": "train+validation",
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro")),
        "per_class_test": {c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score")}
                           | {"support": int(report[c]["support"])} for c in CATEGORIES},
    }


# --------------------------------------------------------------------------- #
# Member 3: clustering of area-month waste-stream profiles                   #
# --------------------------------------------------------------------------- #
def area_month_profiles(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["qty_per_household_kg"] = df["waste_quantity_kg"] / df["households"]
    grouped = df.groupby(["area", "month"], as_index=False)[CLUSTER_FEATURES].mean()
    return grouped


def _cluster_name_and_recommendation(profile: pd.Series, overall: pd.Series) -> tuple[str, str]:
    traits, actions = [], []
    if profile["organic_share_pct"] > overall["organic_share_pct"] + 3:
        traits.append("organic-heavy")
        actions.append("prioritise daily wet-waste collection and composting/biogas capacity")
    if profile["commercial_share_pct"] > overall["commercial_share_pct"] + 8:
        traits.append("commercial/dry-recyclable heavy")
        actions.append("schedule bulk dry-recyclable pickup and commercial segregation audits")
    if profile["segregation_rate_pct"] < overall["segregation_rate_pct"] - 6:
        traits.append("low segregation")
        actions.append("run targeted door-to-door segregation awareness and bin labelling")
    if profile["contamination_rate_pct"] > overall["contamination_rate_pct"] + 4:
        traits.append("high contamination")
        actions.append("add manual sorting checks and feedback to collection crews")
    if profile["qty_per_household_kg"] > overall["qty_per_household_kg"] * 1.15:
        traits.append("high generation")
        actions.append("increase collection frequency/vehicle capacity")
    if not traits:
        traits.append("balanced mixed stream")
        actions.append("maintain standard collection and monitor segregation rate")
    name = " / ".join(traits).capitalize()
    recommendation = ("Targeted segregation: " + "; ".join(actions) + ".")
    return name, recommendation


def train_clustering(daily: pd.DataFrame) -> dict:
    profiles_input = area_month_profiles(daily)
    X = profiles_input[CLUSTER_FEATURES]
    prep = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
    X_scaled = prep.fit_transform(X)
    silhouettes = {}
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit_predict(X_scaled)
        silhouettes[k] = float(silhouette_score(X_scaled, labels))
    best_k = max(silhouettes, key=silhouettes.get)
    kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE).fit(X_scaled)
    labels = kmeans.labels_
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_scaled)
    coords = pca.transform(X_scaled)

    bundle = Pipeline([("prep", prep), ("kmeans", kmeans)])
    joblib.dump(bundle, STRUCTURED_MODEL_DIR / "area_cluster_model.joblib")

    labelled = profiles_input.copy()
    labelled["cluster"] = labels
    overall = X.mean()
    rows = []
    for cluster, group in labelled.groupby("cluster"):
        profile = group[CLUSTER_FEATURES].mean()
        name, recommendation = _cluster_name_and_recommendation(profile, overall)
        rows.append({
            "cluster": int(cluster), "cluster_name": name,
            "area_months": int(len(group)),
            "areas": ", ".join(sorted(group["area"].unique())),
            **{col: round(float(profile[col]), 2) for col in CLUSTER_FEATURES},
            "recommendation": recommendation,
        })
    cluster_profiles = pd.DataFrame(rows).sort_values("cluster")
    cluster_profiles.to_csv(OUTPUT_DIR / "structured_cluster_profiles.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    scatter = axes[0].scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=28)
    axes[0].set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}% variance)")
    axes[0].set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}% variance)")
    axes[0].set_title(f"Area-month clusters (k={best_k}, simulated data)")
    axes[0].legend(*scatter.legend_elements(), title="Cluster", fontsize=8)
    axes[1].plot(list(silhouettes), list(silhouettes.values()), marker="o")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Silhouette by k")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "structured_area_cluster_pca.png", dpi=150)
    plt.close(fig)

    return {
        "task": "Cluster area-month waste-stream profiles (composition, quantity "
                "per household, segregation, contamination, commercial share).",
        "unit": "area-month",
        "records": int(len(profiles_input)),
        "features": CLUSTER_FEATURES,
        "silhouette_by_k": {str(k): v for k, v in silhouettes.items()},
        "selected_k": int(best_k),
        "silhouette": silhouettes[best_k],
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "cluster_profiles": rows,
    }


# --------------------------------------------------------------------------- #
# Evaluation report                                                          #
# --------------------------------------------------------------------------- #
def write_report(metrics: dict) -> Path:
    f, c, cl = metrics["member1_forecast"], metrics["member2_tabular"], metrics["member3_clustering"]
    cand_rows = "\n".join(
        f"| {name} | {r['validation']['mae_kg']:.0f} | {r['validation']['rmse_kg']:.0f} | "
        f"{r['validation']['r2']:.3f} | {r['test']['mae_kg']:.0f} | {r['test']['r2']:.3f} |"
        for name, r in f["candidates"].items())
    class_rows = "\n".join(
        f"| {name} | {r['validation_accuracy']:.3f} | {r['validation_macro_f1']:.3f} |"
        for name, r in c["candidates_validation"].items())
    per_class_rows = "\n".join(
        f"| {cat} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {r['support']} |"
        for cat, r in c["per_class_test"].items())
    cluster_rows = "\n".join(
        f"| {r['cluster']} | {r['cluster_name']} | {r['area_months']} | {r['areas']} | {r['recommendation']} |"
        for r in cl["cluster_profiles"])
    text = f"""# GreenSort structured module - evaluation report

> **Simulated prototype data.** No structured municipal dataset was supplied
> with this project. Every number in this report is computed on the simulated
> dataset generated by `src/structured_data.py` (fixed seed), **not** on real
> municipal records. The module exists so the official problem statement's
> structured-data tasks (forecasting, tabular classification, area clustering)
> are implemented and demonstrable; a real supplied CSV with the same schema
> replaces the simulated files and the same code retrains on it.

## Data

| Dataset | Rows | Columns | Unit |
|---|---|---|---|
| `data/structured/daily_area_collections.csv` | {metrics['data']['daily_rows']} | {metrics['data']['daily_columns']} | one row per area per day, 8 areas, 2024-01-01 to 2025-12-31 |
| `data/structured/waste_load_batches.csv` | {metrics['data']['batch_rows']} | {metrics['data']['batch_columns']} | one row per collected waste load/batch |

Daily schema: date, area, population, households, commercial_share_pct,
is_holiday_festival, rainfall_mm, temperature_c, segregation_rate_pct,
contamination_rate_pct, composition shares (organic/paper/plastic/glass/
metal/cardboard/textile/other, summing to 100%), waste_quantity_kg.

Batch schema: batch_id, date, area, source, collection_method,
collection_frequency_per_week, weight_kg, moisture_pct, contamination_pct,
bulk_density_kg_m3, volume_m3, composition shares, waste_category
(organic/paper/plastic/glass/metal/cardboard/textile/mixed_reject).
Attributes are drawn from overlapping category-conditional distributions,
including a small share of mis-sorted loads whose dominant measured material
differs from the recorded category; no single column determines the label.

Missing values were injected deliberately so imputation is exercised:
daily {metrics['data']['daily_missing_pct']} (percent per column);
batches {metrics['data']['batch_missing_pct']}. Handling: median imputation
for numeric and most-frequent imputation for categorical features, inside
sklearn Pipelines fitted on training data only.

## Member 1 - next-day collection-demand forecasting

Target: next-day `waste_quantity_kg` per area, from lag-1/lag-7/7-day and
28-day rolling means (days up to today only), calendar features of the target
day (known in advance), area, households/population, commercial share,
weather, segregation/contamination and composition.

Split is **time-aware** (no shuffling): train target dates
{f['split']['train_target_dates']}, validation {f['split']['validation_target_dates']},
test {f['split']['test_target_dates']}
({f['split']['train_rows']}/{f['split']['validation_rows']}/{f['split']['test_rows']} rows).
Model selection uses validation MAE only; the selected model is refit on
train+validation and evaluated once on the untouched test period.

| Model | Val MAE (kg) | Val RMSE (kg) | Val R2 | Test MAE (kg) | Test R2 |
|---|---|---|---|---|---|
{cand_rows}

Selected: **{f['app_model']}**. Refit model test metrics:
MAE {f['app_model_test_metrics']['mae_kg']:.0f} kg,
RMSE {f['app_model_test_metrics']['rmse_kg']:.0f} kg,
R2 {f['app_model_test_metrics']['r2']:.3f},
MAPE {f['app_model_test_metrics']['mape_pct']:.2f}%.
Chart: `outputs/structured_forecast_actual_vs_predicted.png`;
per-row test predictions: `outputs/structured_forecast_test_predictions.csv`.
The app forecasts the next 7 days recursively (each prediction feeds the lag
features of the next day; weather/segregation/composition are carried forward
from the last observed day, which the UI states).

## Member 2 - tabular waste-category classification

Stratified 64/16/20 train/validation/test split
({c['split_rows']['train']}/{c['split_rows']['validation']}/{c['split_rows']['test']} rows).
Pipelines impute missing values, one-hot encode categoricals and scale where
the model needs it. Selection by validation macro F1.

| Model | Validation accuracy | Validation macro F1 |
|---|---|---|
{class_rows}

Selected: **{c['selected_by_validation_macro_f1']}** (refit on train+validation).
Test accuracy **{c['test_accuracy']:.3f}**, test macro F1 **{c['test_macro_f1']:.3f}**
(on simulated data).

| Category | Precision | Recall | F1 | Test support |
|---|---|---|---|---|
{per_class_rows}

Confusion matrix: `outputs/structured_tabular_confusion_matrix.png`;
per-class CSV: `outputs/structured_per_class_report.csv`.

## Member 3 - area-month clustering

Unit: **area-month** profile ({cl['records']} records = 8 areas x 24 months),
features: quantity per household, commercial share, segregation,
contamination, rainfall and composition shares. Features are median-imputed
and standardised; K-Means k=2..6 compared by silhouette, selected
**k={cl['selected_k']}** (silhouette {cl['silhouette']:.3f}).
PCA plot + silhouette curve: `outputs/structured_area_cluster_pca.png`;
profiles: `outputs/structured_cluster_profiles.csv`.

| Cluster | Name | Area-months | Areas present | Targeted segregation recommendation |
|---|---|---|---|---|
{cluster_rows}

## Leakage prevention and overfitting controls

- Forecasting uses a time-aware split; lag/rolling features only use days up
  to the current day, and the only target-day inputs are calendar/holiday
  features known in advance.
- All imputation/scaling/encoding lives inside sklearn Pipelines fitted on
  training data only (validation/test never influence preprocessing).
- Model selection uses the validation slice; the test set is used only for
  final reporting. The deployed model is refit on train+validation after
  selection.
- Tree models use depth/leaf/iteration limits (e.g. `min_samples_leaf=2`,
  bounded boosting iterations) and class weighting where supported, to limit
  overfitting and class-imbalance effects.
- Clustering is unsupervised: no category label is an input; profiles are
  interpreted afterwards.

## Limitations

- **Simulated data**: patterns, effect sizes and metrics reflect the
  generator's assumptions, not any real municipality. Do not quote these
  metrics as real-world performance.
- Area-months from the same area are correlated, so clustering is exploratory
  segmentation, not independent-sample inference.
- The 7-day app forecast carries weather/segregation/composition forward;
  real deployment should use weather forecasts and fresh collection records.
- Batch composition shares are assumed measured/estimated at collection;
  real loads may only have noisier estimates.

## Replacing with a real supplied dataset

1. Save the supplied daily records as `data/structured/daily_area_collections.csv`
   and load/batch records as `data/structured/waste_load_batches.csv`, keeping
   the column names above (rename supplied columns to match).
2. Run `python train_structured.py`. It retrains all three models, rewrites
   `outputs/structured_metrics.json`, charts and this report.
3. Restart the app (`streamlit run app.py`); the Municipal planning tab picks
   up the new models. Update the simulated-data captions once real data is in.
"""
    path = OUTPUT_DIR / "structured_evaluation_report.md"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DAILY_CSV.exists() or not BATCH_CSV.exists():
        generate_all()
    daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    batches = pd.read_csv(BATCH_CSV, parse_dates=["date"])
    print(SIMULATED_NOTE)
    forecast_info, _ = train_forecast(daily)
    tabular_info = train_tabular(batches)
    clustering_info = train_clustering(daily)
    metrics = {
        "simulated_data": True,
        "note": SIMULATED_NOTE,
        "data": {
            "daily_rows": int(len(daily)), "daily_columns": int(len(daily.columns)),
            "batch_rows": int(len(batches)), "batch_columns": int(len(batches.columns)),
            "daily_missing_pct": missing_summary(daily),
            "batch_missing_pct": missing_summary(batches),
            "areas": sorted(daily["area"].unique().tolist()),
            "categories": CATEGORIES,
        },
        "member1_forecast": forecast_info,
        "member2_tabular": tabular_info,
        "member3_clustering": clustering_info,
    }
    (OUTPUT_DIR / "structured_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    report_path = write_report(metrics)
    f = forecast_info["app_model_test_metrics"]
    print(f"Member1 forecast ({forecast_info['app_model']}): test MAE {f['mae_kg']:.0f} kg, "
          f"RMSE {f['rmse_kg']:.0f} kg, R2 {f['r2']:.3f}, MAPE {f['mape_pct']:.2f}%")
    print(f"Member2 tabular ({tabular_info['selected_by_validation_macro_f1']}): "
          f"test accuracy {tabular_info['test_accuracy']:.3f}, macro F1 {tabular_info['test_macro_f1']:.3f}")
    print(f"Member3 clustering: k={clustering_info['selected_k']}, "
          f"silhouette {clustering_info['silhouette']:.3f}")
    print(f"Wrote models to {STRUCTURED_MODEL_DIR}, metrics + {report_path.name} to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
