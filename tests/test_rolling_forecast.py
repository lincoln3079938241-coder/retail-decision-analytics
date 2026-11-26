import unittest

import numpy as np
import pandas as pd

from src.weekly_forecast import rolling_weekly_forecasts


def weekly_sales():
    return pd.DataFrame([
        {"commodity_desc": commodity, "week_no": week, "quantity": 1, "sales_value": 20 + rank + week % 9}
        for commodity, rank in zip("ABCDE", range(5))
        for week in range(1, 77)
    ])


class RollingForecastTests(unittest.TestCase):
    def test_future_spike_changes_neither_fixed_origin_selection_nor_forecast(self):
        base = weekly_sales()
        future_bestseller = pd.DataFrame([
            {"commodity_desc": "Future only", "week_no": week, "quantity": 1, "sales_value": 10_000}
            for week in range(61, 77)
        ])
        changed = base.copy()
        changed.loc[(changed["week_no"] > 60) & (changed["commodity_desc"] == "A"), "sales_value"] *= 20
        changed = pd.concat([changed, future_bestseller], ignore_index=True)
        _, baseline, _ = rolling_weekly_forecasts(base, max_origins=2)
        _, prediction, scope = rolling_weekly_forecasts(changed, max_origins=2)

        self.assertNotIn("Future only", scope.loc[scope["origin_week"] == 60, "commodity"].tolist())
        self.assertIn("Future only", scope.loc[scope["origin_week"] == 68, "commodity"].tolist())
        self.assertTrue((scope["test_start_week"] == scope["origin_week"] + 1).all())
        self.assertTrue((scope["test_end_week"] == scope["origin_week"] + 8).all())
        previous_span = baseline.loc[baseline["origin_week"] == 60].reset_index(drop=True)
        changed_span = prediction.loc[prediction["origin_week"] == 60].reset_index(drop=True)
        np.testing.assert_allclose(previous_span["predicted_sales"], changed_span["predicted_sales"])
        self.assertFalse(np.array_equal(previous_span["actual_sales"], changed_span["actual_sales"]))

    def test_origin_needs_a_complete_history_and_test_window(self):
        sales = weekly_sales()
        with self.assertRaisesRegex(ValueError, "52 history weeks"):
            rolling_weekly_forecasts(sales.loc[sales["week_no"] < 60])
