"""Calibration uses real pregame prices and strictly earlier out-of-fold scores."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast import lineup_study, underdogs


class UnderdogTests(unittest.TestCase):
    def setUp(self):
        dates = [day for y in range(2022, 2027) for day in (f"{y}-10-01", f"{y+1}-09-30")]
        self.rows = pd.DataFrame({"Date": dates, "fair": [.3, .6] * 5,
                                  "Home-Team-Win": [0, 1, 1, 0, 0, 1, 1, 0, np.nan, np.nan]},
                                 index=range(5, 15))
        self.members = pd.DataFrame({"a": self.rows.fair + .05, "b": self.rows.fair - .01})

    def test_swap_symmetry_and_round_trip(self):
        fair = np.array([.1, .4, .7, .98])
        model = np.array([.13, .5, .8, .99])
        y = np.array([0, 1, 1, 1])
        mapping = json.loads(json.dumps(underdogs.fit(fair, model, y)))
        self.assertEqual(mapping["games"], 4)
        self.assertGreater(mapping["tilt"], 0)
        forward = underdogs.apply(fair, model, mapping)
        swapped = underdogs.fit(1 - fair, 1 - model, 1 - y)
        np.testing.assert_allclose(forward, 1 - underdogs.apply(1 - fair, 1 - model, swapped))
        self.assertAlmostEqual(underdogs.apply([.5], [.5], mapping)[0], .5)

    def test_weak_signal_shrinks_more_on_longshots(self):
        mapping = underdogs.fit([.5, .5], [.7, .3], [0, 1])
        self.assertTrue(0 < mapping["weight"] < 1)
        fair = np.array([.05, .3, .5])
        delta = underdogs.apply(fair, fair + .02, mapping) - fair
        self.assertTrue(0 < delta[0] < delta[1] < delta[2] < .02)

    def test_prior_season_only_then_expanding_evaluation_window(self):
        rows = self.rows
        p = self.members.mean(axis=1)
        actual = underdogs.calibrate(rows, self.members.iloc[::-1], [2023, 2024, 2025, 2026])
        self.assertTrue(actual.index.equals(rows.index[2:]))
        for start, stop in [(0, 2), (2, 4), (4, 6), (4, 8)]:
            train = rows.index[start:stop]
            test = rows.index[stop:stop + 2]
            mapping = underdogs.fit(rows.fair.loc[train], p.loc[train], rows.loc[train, "Home-Team-Win"])
            expected = underdogs.apply(rows.fair.loc[test], p.loc[test], mapping)
            np.testing.assert_allclose(actual.loc[test], expected)
        rows.loc[rows.Date >= "2025-10-01", "Home-Team-Win"] = np.nan
        replay = underdogs.calibrate(rows, self.members, [2025])
        pd.testing.assert_series_equal(replay, actual.iloc[4:6])

    def test_missing_or_invalid_calibration_fails_closed(self):
        m = self.members
        for bad in [m.iloc[5:], m.iloc[6:], pd.concat([m, m]), m.assign(a=np.nan), m.assign(a=1.01)]:
            with self.assertRaises(ValueError):
                underdogs.calibrate(self.rows, bad, [2026])
        with self.assertRaises(ValueError):
            underdogs.calibrate(self.rows, m, [2025, 2025])
        with self.assertRaises(ValueError):
            underdogs.fit([.3, .7], [.4, .7], [1, 1])
        with self.assertRaises(ValueError):
            underdogs.fit([0, .7], [.4, .7], [0, 1])
        with self.assertRaises(ValueError):
            underdogs.fit(self.rows.fair, m.a.iloc[::-1], self.rows["Home-Team-Win"])
        with self.assertRaises(ValueError):
            underdogs.apply([.5], [.5], dict(tilt=0., weight=1.01))

    def test_grid_reuses_fits_and_excludes_evaluation_seasons(self):
        self.assertEqual(len(set(underdogs.SETTINGS)), 18)
        self.assertIn(underdogs.DEFAULT, underdogs.SETTINGS)
        rows = self.rows.assign(ML_Home=100, ML_Away=-110)
        frames = dict.fromkeys(["none", "raw", "adjusted"], self.members)

        def mock_fit(early, frame, family, key, group, folds):
            self.assertTrue(early.index.equals(frame.index))
            self.assertEqual(early.Date.max(), "2025-09-30")
            self.assertEqual(folds, (2023, 2024))
            return frame

        with patch.object(lineup_study, "fit_members", side_effect=mock_fit) as refit, patch.object(
                underdogs, "SETTINGS", [underdogs.DEFAULT, (20, .1, 0)]):
            table = underdogs.development(rows, frames)
        self.assertEqual(refit.call_count, 6)
        self.assertEqual(table.groupby("frozen").size().tolist(), [12, 12])
        self.assertEqual(set(table.season), {2023, 2024})
