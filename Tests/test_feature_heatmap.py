import unittest

import numpy as np
import pandas as pd

from scripts.feature_heatmap import report, summarize
from src.forecast.candidates import history_features
from src.forecast.features import SCHEMAS
from src.forecast.model import predict, refit_variant


class HeatMapTest(unittest.TestCase):
    def test_earlier_and_same_date_history_unaffected_by_result(self):
        games = pd.DataFrame(dict(Date=["2025-01-02", "2025-01-01", "2025-01-02", "2025-01-03"],
                                  Home="A", Away="B", Win_Margin=[3, -1, 5, 7], fair=.5, Score=220, OU=215))
        initial = history_features(games)
        games.loc[0, ["Score", "Win_Margin"]] = [100, -20]
        revised = history_features(games)
        pd.testing.assert_frame_equal(initial.iloc[:3], revised.iloc[:3])
        self.assertNotEqual(initial.last_net[3], revised.last_net[3])
        self.assertEqual(initial.last_net[1], 0)

    def test_removing_slope_retains_market_offset_and_schema_guard(self):
        x = pd.DataFrame({"market": [-1., 1.]})
        pred = refit_variant(x, [0, 1], x, "moneyline", 5000, [])
        np.testing.assert_allclose(pred, 1 / (1 + np.exp(-x.market)))
        self.assertIn("market", SCHEMAS["moneyline"])
        with self.assertRaisesRegex(ValueError, "schema"):
            predict(x, dict(name="moneyline", columns=[]))

    def test_game_weighting_intervals_and_html(self):
        records = pd.DataFrame([dict(task=task, experiment=kind, year=year, date=str(year),
                                     benefit=benefit, move=1., feature="A & B", bets=False, wins=False, units=0.)
                                for task in ("moneyline", "total") for kind in ("add", "remove")
                                for year, benefit in [(2023, 1.), (2023, 1.), (2024, -2.)]])
        annual, pooled = summarize(records, 100)
        self.assertTrue((pooled.benefit == 0).all())
        self.assertTrue((pooled.lo == -2).all() and (pooled.hi == 1).all())
        self.assertTrue(annual[annual.task == "total"].units.isna().all())
        html = report(annual, pooled, 100)
        self.assertEqual(html.count("<table>"), 6)
        self.assertIn("A &amp; B", html)
        self.assertNotIn("{{", html)
