"""Tests for route/bin-capacity planning."""

from __future__ import annotations

import unittest

import pandas as pd

from src.planning import plan_collection, rank_areas


class PlanningTests(unittest.TestCase):
    def test_capacity_plan(self) -> None:
        forecast = pd.DataFrame(
            {
                "date": ["2026-01-01", "2026-01-02"],
                "area": ["Old Town", "Old Town"],
                "forecast_quantity_kg": [4500.0, 12000.0],
            }
        )
        plan = plan_collection(
            forecast,
            truck_capacity_kg=5000,
            bin_capacity_kg=250,
            safety_margin_pct=10,
        )
        self.assertEqual(plan.loc[0, "truck_trips_required"], 1)
        self.assertEqual(plan.loc[1, "truck_trips_required"], 3)
        self.assertEqual(plan.loc[1, "bins_required"], 53)
        self.assertEqual(plan.loc[1, "collection_priority"], "High")

    def test_area_ranking(self) -> None:
        plans = {
            "A": plan_collection(
                pd.DataFrame({"forecast_quantity_kg": [1000.0, 1000.0]})
            ),
            "B": plan_collection(
                pd.DataFrame({"forecast_quantity_kg": [3000.0, 3000.0]})
            ),
        }
        ranking = rank_areas(plans)
        self.assertEqual(ranking.loc[0, "area"], "B")
        self.assertEqual(ranking.loc[0, "collection_rank"], 1)


if __name__ == "__main__":
    unittest.main()
