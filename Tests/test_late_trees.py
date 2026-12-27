"""Feature and eligibility contracts for the historical XGBoost news study."""
import unittest

import numpy as np
import pandas as pd

from src.forecast import late_lineups, late_trees


class LateTreesTest(unittest.TestCase):
    def setUp(self):
        reports = [c.replace("late_", "report_") for c in late_lineups.COLUMNS]
        self.base = pd.DataFrame(1., index=[3, 6, 9], columns=reports)
        self.base = self.base.assign(market=0., sim_home=.6, dynamic_creation=4.,
                                     dynamic_perimeter=.5, dynamic_depth=2.)
        self.news = pd.DataFrame(0., index=self.base.index, columns=late_lineups.FEATURES)
        self.news["late_covered"] = [1, 0, 1]
        self.news.loc[6, late_lineups.FEATURES] = np.nan
        self.news.loc[3, ["late_out", "late_uncertain", "late_creation"]] = [20., -10., -4.]
        self.news.loc[3, ["late_out_sum", "late_uncertain_sum"]] = [20., -10.]

    def test_width_controls_and_preserved_role_residuals(self):
        blocks = late_trees.designs(self.base, self.news)
        for group, control in late_trees.CONTROLS.items():
            self.assertEqual(blocks[group].shape, blocks[control].shape)
            self.assertEqual(list(blocks[group].index), [3, 9])
            np.testing.assert_allclose(blocks[group].loc[9], blocks[control].loc[9])
        self.assertEqual(blocks["blend"].at[3, "report_out"], 11.)
        self.assertEqual(blocks["blend"].at[3, "dynamic_creation"], 4.)
        for field in ("creation", "perimeter", "depth"):
            def residual(group):
                frame = blocks[group]
                return frame["dynamic_" + field] - frame["report_" + field]
            pd.testing.assert_series_equal(residual("early"), residual("roles"))

    def test_minute_pressure_and_offsetting_changes(self):
        self.news.loc[9, "late_out_sum"] = 30.  # 15 newly lost by each team
        block = late_trees.designs(self.base, self.news)["pressure"]
        self.assertEqual(block.at[3, "late_lost"], 10.)
        self.assertEqual(block.at[3, "late_lost_weighted"], 10.)
        self.assertEqual(block.at[9, "late_lost"], 0.)
        self.assertAlmostEqual(block.at[9, "late_disagreement"], 3.)
        self.news.loc[3, "late_uncertain_sum"] = np.nan
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            late_trees.designs(self.base, self.news)

    def test_adjacent_dates_cannot_change_a_row(self):
        initial = late_trees.designs(self.base, self.news)
        self.news.loc[9, :] = 100.
        self.news.loc[9, "late_covered"] = 1
        revised = late_trees.designs(self.base, self.news)
        for group in late_trees.GROUPS:
            pd.testing.assert_series_equal(initial[group].loc[3], revised[group].loc[3])
