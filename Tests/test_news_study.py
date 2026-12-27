"""Selection integrity and paired late-news evaluation."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.news_report import paired
from src.forecast import late_trees, news_stability, news_study as news, study


class NewsStudyTests(unittest.TestCase):
    def test_paired_bootstrap_keeps_games_together_and_excludes_development(self):
        late = pd.DataFrame(dict(Date=["2024-11-01", "2025-11-01", "2025-11-01"], Home=["BOS", "BOS", "MIN"],
                                 Away="OKC", ML_Home=100, ML_Away=-110, label="xgb/standard",
                                 strategy="agreement", pick="home", units=[1., 1., -1.],
                                 **{"Home-Team-Win": [1, 1, 0]}))
        control = late.assign(units=0., pick="pass")
        stats = paired(late, control).iloc[0]
        self.assertEqual((stats.changed, stats.difference, stats.low, stats.high), (2, 0, 0, 0))
        with self.assertRaises(ValueError):
            paired(late, control.assign(ML_Away=-120))

    def test_width_control_replaces_only_the_group(self):
        before = dict(neural=dict(standard="neural/short/bounded/plain"),
                      xgb=dict(standard="xgb/xgb-5/blend/damped"))
        self.assertEqual(news_stability.controls(before), {"neural": {"standard": "neural/short/zeros/plain"},
                                                          "xgb": {"standard": "xgb/xgb-5/early/damped"}})

    def test_repeat_preserves_first_group_and_uses_disjoint_seeds(self):
        frame = pd.DataFrame(np.zeros((2, 40)))
        with patch.object(news_stability, "comparisons", return_value={"pooled": None}) as compare:
            results = dict(news_stability.repeat(None, frame, True))
            self.assertEqual(set(results), {"pooled", "pooled-repeat"})
            self.assertEqual(list(compare.call_args_list[0].args[1]), list(range(20)))
            self.assertEqual(list(compare.call_args_list[1].args[1]), list(range(20, 40)))
        with self.assertRaises(ValueError):
            list(news_stability.repeat(None, frame.rename(columns={39: 0}), True))

    def test_three_votes_can_only_veto_and_never_create_a_pick(self):
        base = pd.DataFrame(dict(pick=["home", "away", "pass"], units=[1., -1., 0.], stressed=[.99, -1., 0.]))
        votes = [base, base, base.assign(pick="home"), base.assign(pick="pass")]
        actual = news_stability.agreement(base, votes)
        self.assertEqual(actual.pick.tolist(), ["home", "pass", "pass"])
        self.assertEqual(actual.stressed.tolist(), [.99, 0., 0.])
        self.assertEqual(base.units.tolist(), [1., -1., 0.])
        with self.assertRaises(ValueError):
            news_stability.agreement(base, votes[:3])
        with self.assertRaises(ValueError):
            news_stability.agreement(base, [base.iloc[::-1], *votes[1:]])

    def test_rankings_ignore_controls_and_later_results(self):
        records = []
        for group, floor, capped, n in [("early", 30, 20, 40), ("zeros", 30, 30, 40),
                                        ("blend", 10, -5, 15), ("roles", 5, 2, 12),
                                        ("changes", 8, 4, 9)]:
            for year in (2023, 2024, 2025):
                records.append(dict(name=group, group=group, period=year, loss=.6, gain=0.,
                                    bets=40, capped_bets=n, capped_floor=capped,
                                    floor=floor if year != 2025 else -1000.))
        table = pd.DataFrame(records)
        self.assertEqual(news.select(table), {"standard": "blend", "robust": "roles"})
        with self.assertRaises(ValueError):
            news.select(table[table.period.ne(2024)])

    def test_selection_fits_only_seen_seasons(self):
        rows = pd.DataFrame(dict(Date=[f"{y}-10-01" for y in range(2021, 2027)], fair=.5, ML_Home=-110,
                                 ML_Away=-110, **{"Home-Team-Win": [0, 1] * 3}))
        frames = {"early": rows[["fair"]]}
        def fit(data, inputs, family, folds):
            self.assertLess(data.Date.max(), "2025-10-01")
            self.assertTrue(inputs["early"].index.equals(data.index))
            return lambda key, group: pd.DataFrame({1: data.fair})
        with patch.object(news, "fit", side_effect=fit), patch.object(news.lineup_study, "calibrated",
                return_value=rows.fair.iloc[2:4]), patch.object(late_trees, "CONFIGS", {"key": {}}), \
                patch.object(late_trees, "GROUPS", ["blend"]):
            first = news.develop(rows, frames, "xgb")
            rows.loc[rows.index >= 4, "Home-Team-Win"] = 1 - rows["Home-Team-Win"]
            pd.testing.assert_frame_equal(first, news.develop(rows, frames, "xgb"))

    def test_cold_start_and_target_labels_cannot_touch_same_season(self):
        rows = pd.DataFrame(dict(Date=[f"{y}-10-0{d}" for y in range(2022, 2027) for d in (1, 2)],
                                 fair=.5, **{"Home-Team-Win": [0, 1] * 5}))
        members = pd.DataFrame({1: [.41, .56] * 5, 2: [.45, .52] * 5})
        estimates = news.estimate(rows, members, False)
        np.testing.assert_allclose(estimates.iloc[:2], members.iloc[:2].mean(axis=1))
        years = study.years_for(rows)
        for year in years.unique():
            flipped = rows.copy()
            flipped.loc[years >= year, "Home-Team-Win"] = 1 - rows["Home-Team-Win"]
            changed = news.estimate(flipped, members, False)
            pd.testing.assert_series_equal(estimates[years <= year], changed[years <= year])

    def test_quiet_games_keep_exact_early_estimates_after_calibration(self):
        early = pd.Series([.3, .4, .5])
        late = pd.Series([.6, .7, .8])
        changes = pd.Series([True, False, True])
        self.assertEqual(list(news.protect(early, late, changes)), [.6, .4, .8])
        with self.assertRaises(ValueError):
            news.protect(early, late[::-1], changes)
