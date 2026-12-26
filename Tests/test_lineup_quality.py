import unittest

import numpy as np
import pandas as pd

from src.forecast.lineup_quality import COLUMNS, build


def inputs():
    # (home, away). Both teams have a two-point advantage over their
    # box-score estimates but different continuity and absent minutes.
    ratings = dict(lineup_offense=(4., 2.), lineup_defense=(2., 1.),
                   impact_offense=(3., 1.), impact_defense=(1., 0.),
                   lineup_bench=(.8, .6), dynamic_lost_minutes=(60., 0.),
                   lineup_continuity=(.5, .25), rot_overlap=(.8, .8))
    values = dict(lineup_covered=1., rot_covered=1.)
    for key, (home, away) in ratings.items():
        values[key] = home - away
        values[key + "_sum"] = home + away
    return pd.DataFrame(values, index=[44, 7])


class LineupQualityTests(unittest.TestCase):
    def test_team_weights_and_sign(self):
        x = inputs()
        actual = build(x)
        self.assertEqual(list(actual), COLUMNS)
        self.assertTrue(actual.index.equals(x.index))
        np.testing.assert_allclose(actual.iloc[0], [.2, -.2])
        gaps = [c for c in x if not c.endswith(("_sum", "_covered"))]
        x[gaps] *= -1
        np.testing.assert_allclose(build(x), -actual)

    def test_missing_history_is_neutral_and_no_future_rows_needed(self):
        x = inputs()
        first = build(x.iloc[:1])
        x.loc[7, "lineup_bench"] = 100.
        x["Score"] = [300, 200]
        pd.testing.assert_frame_equal(first, build(x).iloc[:1])
        x.loc[7, "lineup_covered"] = 0
        x.loc[44, "rot_covered"] = 0
        np.testing.assert_array_equal(build(x), 0.)

    def test_no_turnover_or_complete_disruption(self):
        x = inputs().assign(dynamic_lost_minutes=0., dynamic_lost_minutes_sum=[0., 480.])
        features = build(x)
        self.assertEqual(features.loc[44, "lineup_replacement"], 0.)
        self.assertEqual(features.loc[7, "lineup_adjustment"], 0.)
