"""Route and bin-capacity planning from collection-demand forecasts.

This is a transparent planning layer, not another ML model: Member 1
forecasts demand, then simple capacity arithmetic converts demand into
truck trips, bin capacity, and collection priority.
"""

from __future__ import annotations

import math

import pandas as pd


def plan_collection(
    forecast: pd.DataFrame,
    truck_capacity_kg: float = 5000.0,
    bin_capacity_kg: float = 240.0,
    safety_margin_pct: float = 10.0,
) -> pd.DataFrame:
    """Convert a demand forecast into daily truck/bin requirements."""
    if truck_capacity_kg <= 0 or bin_capacity_kg <= 0:
        raise ValueError("Truck and bin capacities must be positive.")
    if safety_margin_pct < 0:
        raise ValueError("Safety margin cannot be negative.")

    plan = forecast.copy()
    plan["planned_quantity_kg"] = plan["forecast_quantity_kg"] * (
        1.0 + safety_margin_pct / 100.0
    )
    plan["truck_trips_required"] = plan["planned_quantity_kg"].map(
        lambda kg: max(1, math.ceil(kg / truck_capacity_kg))
    )
    plan["bins_required"] = plan["planned_quantity_kg"].map(
        lambda kg: max(1, math.ceil(kg / bin_capacity_kg))
    )
    plan["truck_utilisation_pct"] = (
        100.0
        * plan["planned_quantity_kg"]
        / (plan["truck_trips_required"] * truck_capacity_kg)
    ).round(1)

    def priority(row: pd.Series) -> str:
        if row["truck_utilisation_pct"] >= 90 or row["truck_trips_required"] >= 3:
            return "High"
        if row["truck_utilisation_pct"] >= 70 or row["truck_trips_required"] >= 2:
            return "Medium"
        return "Normal"

    plan["collection_priority"] = plan.apply(priority, axis=1)
    return plan


def rank_areas(plans: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rank areas by forecast demand and peak-day pressure."""
    rows = []
    for area, plan in plans.items():
        rows.append(
            {
                "area": area,
                "forecast_7d_kg": float(plan["forecast_quantity_kg"].sum()),
                "peak_day_kg": float(plan["forecast_quantity_kg"].max()),
                "planned_7d_kg": float(plan["planned_quantity_kg"].sum()),
                "truck_trips_7d": int(plan["truck_trips_required"].sum()),
                "peak_bins_required": int(plan["bins_required"].max()),
                "high_priority_days": int(
                    (plan["collection_priority"] == "High").sum()
                ),
            }
        )
    ranking = pd.DataFrame(rows).sort_values(
        ["forecast_7d_kg", "peak_day_kg"], ascending=False
    ).reset_index(drop=True)
    ranking.insert(0, "collection_rank", range(1, len(ranking) + 1))
    return ranking
