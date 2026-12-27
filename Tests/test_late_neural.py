"""No external data or TensorFlow required for feature and chronological checks."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast import late_lineups, late_neural, lineup_study


class LateNeuralTests(unittest.TestCase):
    def test_transforms_preserve_pairing_and_quiet_games(self):
        news = pd.DataFrame(0., index=[12, 3, 17], columns=late_lineups.COLUMNS)
        news.loc[3, ["late_out", "late_uncertain", "late_creation"]] = [30., -30., 10.]
        news.loc[17] = np.nan
        base = news.rename(columns=lambda c: c.replace("late_", "report_")) * 0.
        base["market"] = .5
        frames = late_neural.designs(base, news.assign(late_covered=[1, 1, 0]))
        for frame in frames.values():
            self.assertEqual(list(frame.index), [12, 3])
            self.assertTrue(np.isfinite(frame.to_numpy()).all())
        pd.testing.assert_series_equal(frames["partial"].loc[12], frames["early"].loc[12])
        self.assertEqual(frames["partial"].at[3, "report_out"], 7.5)
        self.assertEqual(frames["gated"].at[3, "minutes"], 0.)
        self.assertAlmostEqual(frames["gated"].at[3, "creation"], np.tanh(2.))
        self.assertEqual(list(frames["bounded"]), list(frames["zeros"]))
        self.assertTrue(frames["bounded"][late_lineups.COLUMNS].abs().le(1).all().all())

    def test_gated_uses_only_previous_season_labels_and_leaves_quiet_games_unchanged(self):
        rows = pd.DataFrame({"Date": [f"{year}-11-0{i}" for year in range(2021, 2025) for i in [1, 2]],
                             "Home-Team-Win": [1, 0] * 4, "fair": .5})
        news = pd.DataFrame(dict(minutes=[1., 0.] * 4, creation=0.))
        members = pd.DataFrame({1: .48, 2: .51}, index=rows.index[2:])

        def predict(data):
            return late_neural.fit_members(data, {"gated": news}, "short", "gated",
                                           lineup_study.DEV, early=members)

        scores = predict(rows)
        pd.testing.assert_frame_equal(scores.iloc[1::2], members.iloc[1::2])
        self.assertTrue((scores.iloc[::2] > members.iloc[::2]).all().all())
        flipped = rows.copy()
        flipped.loc[4:, "Home-Team-Win"] = 1 - flipped.loc[4:, "Home-Team-Win"]
        other = predict(flipped)
        pd.testing.assert_frame_equal(scores.loc[:5], other.loc[:5])
        self.assertTrue((scores.loc[6] > other.loc[6]).all())
        pd.testing.assert_frame_equal(predict(rows), scores)

    def test_base_fit_only_sees_requested_rows(self):
        base = pd.DataFrame(dict(market=[.4, .55, .5]), index=[1, 4, 5])
        rows = base.loc[[1, 4]]
        with patch.object(lineup_study, "fit_members") as fit:
            late_neural.fit_members(rows, {"early": base}, "n16", "early", lineup_study.DEV)
        pd.testing.assert_frame_equal(fit.call_args.args[1], rows)
