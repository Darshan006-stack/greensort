"""Simulated municipal structured-data generation for GreenSort.

IMPORTANT HONESTY NOTE
----------------------
No structured municipal dataset was supplied with this project.  The CSVs
produced here are a clearly labelled SIMULATED prototype dataset (fixed seed),
created only so the forecasting / tabular-classification / clustering code
required by the official GreenSort problem statement can be built, tested and
demonstrated end to end.  They are NOT real municipal records, and every
metric computed from them is a metric on simulated data.  A real supplied CSV
with the same schema (see ``DAILY_COLUMNS`` / ``BATCH_COLUMNS`` and the
README) can replace the generated files without changing the training code.

Run:
    python -m src.structured_data          # writes data/structured/*.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT

SEED = 20261223
STRUCTURED_DATA_DIR = PROJECT_ROOT / "data" / "structured"
DAILY_CSV = STRUCTURED_DATA_DIR / "daily_area_collections.csv"
BATCH_CSV = STRUCTURED_DATA_DIR / "waste_load_batches.csv"

SIMULATED_NOTE = (
    "Simulated prototype data (fixed seed) - not real municipal records. "
    "Metrics computed from it describe the simulated data only."
)

AREAS = [
    "North Residential",
    "Central Market",
    "East Industrial",
    "South Residential",
    "West University",
    "Old Town",
    "Lakeview",
    "Airport Road",
]

# Latent waste-load categories for the tabular classifier.  These align with
# the material classes in the official statement / RealWaste image module,
# plus an explicit mixed/reject class for contaminated loads.
CATEGORIES = [
    "organic",
    "paper",
    "plastic",
    "glass",
    "metal",
    "cardboard",
    "textile",
    "mixed_reject",
]

COMPOSITION_COLUMNS = [f"{c}_share_pct" for c in CATEGORIES[:-1]] + ["other_share_pct"]
# composition columns map 1:1 onto the first 7 categories + "other"

DAILY_COLUMNS = [
    "date",
    "area",
    "population",
    "households",
    "commercial_share_pct",
    "is_holiday_festival",
    "rainfall_mm",
    "temperature_c",
    "segregation_rate_pct",
    "contamination_rate_pct",
    *COMPOSITION_COLUMNS,
    "waste_quantity_kg",
]

BATCH_COLUMNS = [
    "batch_id",
    "date",
    "area",
    "source",
    "collection_method",
    "collection_frequency_per_week",
    "weight_kg",
    "moisture_pct",
    "contamination_pct",
    "bulk_density_kg_m3",
    "volume_m3",
    *COMPOSITION_COLUMNS,
    "waste_category",
]

SOURCES = ["household", "commercial", "market", "institution"]
COLLECTION_METHODS = ["door_to_door", "community_bin", "transfer_station", "bulk_pickup"]

# Fixed month-day festival/holiday calendar (known in advance, so the
# next-day holiday flag is a legitimate forecasting feature, not leakage).
HOLIDAY_MONTH_DAYS = {
    (1, 1), (1, 14), (3, 14), (4, 14), (5, 1), (8, 15), (8, 27),
    (10, 2), (10, 20), (10, 21), (10, 22), (11, 5), (12, 25), (12, 31),
}


def is_holiday(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    idx = pd.DatetimeIndex(dates)
    return np.array([(m, d) in HOLIDAY_MONTH_DAYS for m, d in zip(idx.month, idx.day)], dtype=int)


# --------------------------------------------------------------------------- #
# Daily area collection records (Member 1 forecasting + Member 3 clustering)  #
# --------------------------------------------------------------------------- #
def generate_daily(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    n_days = len(dates)
    doy = dates.day_of_year.to_numpy(dtype=float)
    dow = dates.day_of_week.to_numpy()  # Monday=0
    holiday = is_holiday(dates)
    trend = np.linspace(0.0, 0.06, n_days)  # ~6% growth over two years
    annual = 1.0 + 0.10 * np.sin(2 * np.pi * (doy - 100) / 365.25)
    dow_factor = np.array([0.96, 0.95, 0.97, 0.99, 1.03, 1.10, 1.06])[dow]

    # Shared city weather with monsoon-like rainfall seasonality (Jun-Sep).
    temp_city = 27 + 5.5 * np.sin(2 * np.pi * (doy - 80) / 365.25) + rng.normal(0, 1.2, n_days)
    monsoon = np.exp(-0.5 * ((dates.month.to_numpy() - 7.5) / 1.4) ** 2)
    rain_city = np.where(
        rng.random(n_days) < 0.12 + 0.45 * monsoon,
        rng.gamma(shape=1.6, scale=4 + 14 * monsoon),
        0.0,
    )

    area_params = []
    for i, area in enumerate(AREAS):
        households = int(rng.integers(9000, 26000))
        area_params.append(
            dict(
                area=area,
                households=households,
                population=int(households * rng.uniform(3.2, 4.1)),
                commercial=float(np.clip(rng.normal(28, 14), 6, 62)),
                segregation_base=float(np.clip(rng.normal(58, 13), 30, 85)),
                per_household_kg=float(rng.uniform(1.5, 2.3)),
                # area composition profile (Dirichlet around a city mean)
                comp_alpha=np.array([34, 9, 13, 5, 4, 8, 5, 9], dtype=float)
                * rng.uniform(0.55, 1.5, size=8),
            )
        )
    # Make two areas recognisably different so clustering has signal.
    area_params[1]["commercial"] = 58.0   # Central Market
    area_params[1]["comp_alpha"] *= np.array([1.5, 0.8, 1.2, 0.7, 0.6, 1.4, 0.6, 1.2])
    area_params[2]["commercial"] = 48.0   # East Industrial
    area_params[2]["comp_alpha"] *= np.array([0.5, 1.2, 1.4, 1.1, 2.2, 1.3, 0.8, 1.0])
    area_params[4]["segregation_base"] = 80.0  # West University segregates well
    area_params[5]["segregation_base"] = 38.0  # Old Town segregates poorly

    frames = []
    for p in area_params:
        # AR(1) noise gives day-to-day autocorrelation.
        eps = rng.normal(0, 0.055, n_days)
        ar = np.zeros(n_days)
        for t in range(1, n_days):
            ar[t] = 0.55 * ar[t - 1] + eps[t]
        rain = np.clip(rain_city * rng.uniform(0.8, 1.2) + rng.normal(0, 0.4, n_days), 0, None)
        temp = temp_city + rng.normal(0, 0.5, n_days)
        segregation = np.clip(
            p["segregation_base"] + 4 * np.sin(2 * np.pi * doy / 365.25)
            + trend * 60 + rng.normal(0, 3.5, n_days), 5, 97,
        )
        contamination = np.clip(46 - 0.42 * segregation + rng.normal(0, 3.0, n_days), 2, 60)
        commercial = np.clip(p["commercial"] + rng.normal(0, 1.5, n_days), 2, 80)
        qty = (
            p["households"] * p["per_household_kg"]
            * (1 + 0.006 * commercial)
            * dow_factor * annual * (1 + trend)
            * (1 + 0.16 * holiday)
            * (1 - 0.0018 * rain)
            * np.exp(ar)
        )
        comp = rng.dirichlet(p["comp_alpha"] * 3.0, size=n_days) * 100.0
        frame = pd.DataFrame(
            {
                "date": dates,
                "area": p["area"],
                "population": p["population"],
                "households": p["households"],
                "commercial_share_pct": commercial.round(2),
                "is_holiday_festival": holiday,
                "rainfall_mm": rain.round(2),
                "temperature_c": temp.round(2),
                "segregation_rate_pct": segregation.round(2),
                "contamination_rate_pct": contamination.round(2),
                "waste_quantity_kg": qty.round(1),
            }
        )
        for j, col in enumerate(COMPOSITION_COLUMNS):
            frame[col] = comp[:, j].round(2)
        frames.append(frame)

    daily = pd.concat(frames, ignore_index=True).sort_values(["date", "area"]).reset_index(drop=True)
    daily = daily[DAILY_COLUMNS]
    # Documented missingness so imputation in the pipelines is real work.
    daily = _inject_missing(daily, rng, {
        "rainfall_mm": 0.02, "temperature_c": 0.015,
        "segregation_rate_pct": 0.03, "contamination_rate_pct": 0.03,
        "commercial_share_pct": 0.01,
    })
    return daily


# --------------------------------------------------------------------------- #
# Structured waste-load batches (Member 2 tabular classification)             #
# --------------------------------------------------------------------------- #
# Per-category attribute distributions.  Distributions deliberately overlap
# and no single column determines the label (no deterministic leakage).
_CATEGORY_PROFILE = {
    #            moisture(mean,sd)  density(mean,sd)  weight lognormal(mu,sigma)  contamination(mean,sd)
    "organic":      ((62, 13), (520, 130), (5.6, 0.7), (14, 8)),
    "paper":        ((14, 7),  (180, 60),  (4.9, 0.7), (10, 6)),
    "plastic":      ((10, 6),  (95, 35),   (4.6, 0.7), (13, 7)),
    "glass":        ((6, 4),   (620, 150), (5.3, 0.6), (7, 5)),
    "metal":        ((7, 5),   (780, 220), (5.4, 0.7), (8, 5)),
    "cardboard":    ((16, 8),  (140, 50),  (5.0, 0.7), (11, 6)),
    "textile":      ((18, 9),  (210, 70),  (4.8, 0.6), (15, 8)),
    "mixed_reject": ((34, 15), (330, 140), (5.7, 0.8), (38, 13)),
}
_SOURCE_PROBS = {
    "organic":      [0.45, 0.20, 0.25, 0.10],
    "paper":        [0.40, 0.30, 0.10, 0.20],
    "plastic":      [0.45, 0.30, 0.15, 0.10],
    "glass":        [0.40, 0.35, 0.10, 0.15],
    "metal":        [0.25, 0.45, 0.10, 0.20],
    "cardboard":    [0.30, 0.45, 0.15, 0.10],
    "textile":      [0.55, 0.20, 0.10, 0.15],
    "mixed_reject": [0.50, 0.20, 0.18, 0.12],
}
_METHOD_PROBS = {
    "organic":      [0.50, 0.30, 0.10, 0.10],
    "paper":        [0.35, 0.25, 0.15, 0.25],
    "plastic":      [0.40, 0.35, 0.10, 0.15],
    "glass":        [0.30, 0.30, 0.20, 0.20],
    "metal":        [0.25, 0.20, 0.20, 0.35],
    "cardboard":    [0.30, 0.25, 0.15, 0.30],
    "textile":      [0.45, 0.30, 0.10, 0.15],
    "mixed_reject": [0.35, 0.40, 0.15, 0.10],
}
_CATEGORY_PROBS = np.array([0.24, 0.12, 0.16, 0.09, 0.09, 0.11, 0.07, 0.12])


def generate_batches(rng: np.random.Generator, n_rows: int = 6000) -> pd.DataFrame:
    labels = rng.choice(CATEGORIES, size=n_rows, p=_CATEGORY_PROBS)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 731, n_rows), unit="D")

    # Composition: dominant material share is high but noisy/overlapping;
    # mixed loads are flatter.  Remainder spread by a Dirichlet draw.
    comp = np.zeros((n_rows, 8))
    for i, label in enumerate(labels):
        rest = rng.dirichlet(np.ones(8) * 1.1)
        if label == "mixed_reject":
            comp[i] = rng.dirichlet(np.array([3.2, 1.2, 1.8, 0.8, 0.7, 1.1, 0.8, 2.4]))
        else:
            dominant = np.clip(rng.normal(0.40, 0.18), 0.12, 0.85)
            idx = CATEGORIES.index(label)
            if rng.random() < 0.07:
                # Mis-sorted load: a different material dominates the measured
                # composition, so composition alone cannot reveal the label.
                idx = int(rng.choice([j for j in range(7) if j != idx]))
            comp[i] = rest * (1 - dominant)
            comp[i, idx] += dominant
    comp *= 100.0

    moisture = np.empty(n_rows); density = np.empty(n_rows)
    weight = np.empty(n_rows); contamination = np.empty(n_rows)
    source = np.empty(n_rows, dtype=object); method = np.empty(n_rows, dtype=object)
    for label in CATEGORIES:
        mask = labels == label
        k = int(mask.sum())
        (m_mu, m_sd), (d_mu, d_sd), (w_mu, w_sd), (c_mu, c_sd) = _CATEGORY_PROFILE[label]
        moisture[mask] = np.clip(rng.normal(m_mu, m_sd * 1.5, k), 1, 95)
        density[mask] = np.clip(rng.normal(d_mu, d_sd * 1.6, k), 30, 1400)
        weight[mask] = rng.lognormal(w_mu, w_sd, k)
        contamination[mask] = np.clip(rng.normal(c_mu, c_sd * 1.4, k), 0, 90)
        source[mask] = rng.choice(SOURCES, size=k, p=_SOURCE_PROBS[label])
        method[mask] = rng.choice(COLLECTION_METHODS, size=k, p=_METHOD_PROBS[label])

    batches = pd.DataFrame(
        {
            "batch_id": [f"B{i:05d}" for i in range(n_rows)],
            "date": dates,
            "area": rng.choice(AREAS, size=n_rows),
            "source": source,
            "collection_method": method,
            "collection_frequency_per_week": rng.choice([1, 2, 3, 5, 7], size=n_rows,
                                                      p=[0.12, 0.28, 0.30, 0.18, 0.12]),
            "weight_kg": weight.round(1),
            "moisture_pct": moisture.round(1),
            "contamination_pct": contamination.round(1),
            "bulk_density_kg_m3": density.round(0),
            "volume_m3": (weight / density * rng.normal(1.0, 0.06, n_rows)).round(3),
            "waste_category": labels,
        }
    )
    for j, col in enumerate(COMPOSITION_COLUMNS):
        batches[col] = comp[:, j].round(2)
    batches = batches[BATCH_COLUMNS].sort_values("date").reset_index(drop=True)
    batches["batch_id"] = [f"B{i:05d}" for i in range(len(batches))]
    batches = _inject_missing(batches, rng, {
        "moisture_pct": 0.04, "weight_kg": 0.02, "contamination_pct": 0.03,
        "bulk_density_kg_m3": 0.03, "source": 0.02, "collection_method": 0.02,
    })
    return batches


def _inject_missing(df: pd.DataFrame, rng: np.random.Generator,
                    rates: dict[str, float]) -> pd.DataFrame:
    df = df.copy()
    for col, rate in rates.items():
        mask = rng.random(len(df)) < rate
        df.loc[mask, col] = np.nan
    return df


def generate_all(out_dir: Path = STRUCTURED_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate both simulated datasets deterministically and write CSVs."""
    rng = np.random.default_rng(SEED)
    daily = generate_daily(rng)
    batches = generate_batches(rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_dir / DAILY_CSV.name, index=False)
    batches.to_csv(out_dir / BATCH_CSV.name, index=False)
    return daily, batches


def missing_summary(df: pd.DataFrame) -> dict[str, float]:
    """Percentage missing per column (only columns with any missing)."""
    pct = (df.isna().mean() * 100).round(2)
    return {str(k): float(v) for k, v in pct.items() if v > 0}


if __name__ == "__main__":
    daily_df, batch_df = generate_all()
    print(SIMULATED_NOTE)
    print(f"daily_area_collections.csv: {len(daily_df)} rows x {len(daily_df.columns)} cols, "
          f"missing % {missing_summary(daily_df)}")
    print(f"waste_load_batches.csv: {len(batch_df)} rows x {len(batch_df.columns)} cols, "
          f"missing % {missing_summary(batch_df)}")
