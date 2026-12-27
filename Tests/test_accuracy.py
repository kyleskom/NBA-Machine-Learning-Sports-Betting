import unittest

import numpy as np
import pandas as pd

from scripts.accuracy_heatmap import grid
from src.forecast import accuracy
from src.forecast.minute_model import role_changes


class AccuracyTests(unittest.TestCase):
    def test_feature_routing_and_duplicate_detection(self):
        frame = pd.DataFrame(dict(a=[1.], a_sum=[2.]))
        block = frame, {"Quality": ["a", "a_sum"]}
        money, groups = accuracy.features_for("moneyline", [block])
        self.assertEqual(list(money), ["a"])
        self.assertEqual(groups["Quality"], ["a"])
        totals, _ = accuracy.features_for("total", [block])
        self.assertEqual(list(totals), ["a_sum"])
        with self.assertRaises(ValueError):
            accuracy.features_for("total", [block, block])

    def test_day_clusters_and_improvement_sign(self):
        gain = accuracy.paired([1., 0.], [.4, .4], [.8, .2], ["d", "d"])
        self.assertGreater(gain["gain"], 0)
        self.assertEqual(gain["accuracy_gain"], .5)
        self.assertEqual(gain["gain_low"], gain["gain_high"])

    def test_paired_report_fits_exclude_pushes_and_future_labels(self):
        rows = pd.DataFrame([dict(Date=f"{year}-11-{i+1:02}", Home="BOS", Away="ATL",
                                  Score=210 + i % 3 - 1, OU=210.)
                             for year in [2024, 2025, 2026] for i in range(9)])
        x = pd.DataFrame({"old": np.arange(len(rows)) % 2, "new": np.arange(len(rows)) % 3})

        def run():
            return accuracy.compare(rows, x, "total", x[["old"]], x[["new"]],
                                    {"Player <form>": ["new"]}, reports=True)

        table, initial = run()
        self.assertEqual(len(initial), 12)
        self.assertIn("Player &lt;form&gt;", grid(table, "gain", 10000))
        rows.loc[rows.Date >= "2025", "Score"] = 420 - rows.Score
        _, second = run()
        held = initial.Date < "2026"
        pd.testing.assert_series_equal(initial.loc[held, "ridge-500 expanded"],
                                       second.loc[held, "ridge-500 expanded"])
        with self.assertRaises(ValueError):
            accuracy.compare(rows, x, "total", x[["old"]], x[["new"]].iloc[::-1], {}, reports=True)

    def test_out_of_fold_roles_use_only_projection_and_prior_inputs(self):
        game = pd.DataFrame([dict(Date="2025-12-02", Home="BOS", Away="ATL")], index=[71])
        players = pd.DataFrame(dict(Date="2025-12-02", team=[1610612738, 1610612737],
                                    baseline=[25., 12.], creation=[1., .5], perimeter=[0., .2],
                                    actual=[40., 0.]))
        learned = pd.Series([21., 16.])
        signals = role_changes(game, players, learned)
        self.assertEqual(signals.loc[71, "learned_creation"], -6.)
        self.assertEqual(signals.loc[71, "learned_creation_sum"], -2.)
        players.actual = np.nan
        pd.testing.assert_frame_equal(signals, role_changes(game, players, learned))
        with self.assertRaises(ValueError):
            role_changes(game, players, learned.iloc[:1])
