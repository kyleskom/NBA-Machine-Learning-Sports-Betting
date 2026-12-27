"""Synthetic player folds prevent leakage and test team-minute constraints."""
from importlib.util import find_spec
import unittest

import numpy as np
import pandas as pd

from src.forecast.minute_model import _project, fit_minutes


def players():
    rows = []
    dates = [f"2025-09-{day:02}" for day in range(1, 31)]
    dates += ["2025-10-01", "2026-04-01", "2026-10-01", "2027-10-01"]
    for day in dates:
        for team in (1, 2):
            for i in range(9):
                rows.append(dict(Date=day, team=team, pid=f"player-{team}-{i}", actual=48 - i * 5,
                                 baseline=240 / 9, adjusted=30. if i < 8 else 0.,
                                 last=41 - i * 4, recent=40 - i * 4, average=39 - i * 4,
                                 variability=5., appearances=7., status_weight=float(i < 8),
                                 out_minutes=240 / 9))
    return pd.DataFrame(rows).sample(frac=1, random_state=42)


class MinuteModelTests(unittest.TestCase):
    def test_announced_limits_survive_model_corrections_and_redistribution(self):
        group = pd.DataFrame(dict(Date="2026-10-01", team=1, status_weight=[1.] * 7,
                                  minute_cap=[0., 15.] + [48.] * 5))
        raw = np.array([80., 60.] + [20.] * 5)
        np.testing.assert_allclose(_project(group, raw), [0., 15.] + [45.] * 5)
        group.loc[2, "minute_cap"] = 12.
        with self.assertRaisesRegex(ValueError, "240"):
            _project(group, raw)
        group.loc[2, "minute_cap"] = np.nan
        with self.assertRaisesRegex(ValueError, "cap"):
            _project(group, raw)

    def test_explicit_out_even_when_only_five_eligible(self):
        group = pd.DataFrame(dict(Date="2026-10-01", team=1, status_weight=[1.] * 5 + [0.]))
        raw = np.array([98., 32., 6., -5., 0., 35.])
        np.testing.assert_allclose(_project(group, raw), [48.] * 5 + [0.])
        group.loc[0, "status_weight"] = 0.
        with self.assertRaisesRegex(ValueError, "240"):
            _project(group, raw)

    def test_invalid_keys_and_no_past_rows(self):
        frame = players()
        with self.assertRaisesRegex(ValueError, "unique"):
            fit_minutes(pd.concat([frame, frame.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "No prior"):
            fit_minutes(frame[frame.Date == "2025-10-01"])
        self.assertTrue(fit_minutes(frame[frame.Date < "2025-10-01"]).empty)

    @unittest.skipUnless(find_spec("xgboost"), "requires optional XGBoost")
    def test_chronological_output_and_rebalancing(self):
        frame = players()
        result = fit_minutes(frame)
        held = frame[frame.Date.between("2025-10-01", "2027-09-30")]
        self.assertTrue(held.index.equals(result.index))
        self.assertTrue(result.between(0., 48.).all())
        self.assertTrue((result[held.status_weight == 0] == 0.).all())
        np.testing.assert_allclose(result.groupby([held.Date, held.team]).sum(), 240.)
        self.assertGreater(result[held.recent == 40].mean(), result[held.recent == 12].mean())

    @unittest.skipUnless(find_spec("xgboost"), "requires optional XGBoost")
    def test_targets_never_enter_their_own_fold(self):
        frame = players()
        original = fit_minutes(frame)
        frame.loc[frame.Date >= "2025-10-01", "actual"] = 0.
        frame["postgame_extra"] = np.arange(len(frame))
        changed = fit_minutes(frame)
        first_fold = frame.loc[original.index, "Date"] < "2026-10-01"
        pd.testing.assert_series_equal(original[first_fold], changed[first_fold])
        # The latest held-out targets need not even exist to obtain its predictions.
        frame.loc[frame.Date >= "2026-10-01", "actual"] = np.nan
        pd.testing.assert_series_equal(changed, fit_minutes(frame))


if __name__ == "__main__":
    unittest.main()
