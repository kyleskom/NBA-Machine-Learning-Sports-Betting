"""Offline tests for the historical five-player feature experiment."""
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.lineup_report import compare
from src.forecast import active_units, lineup_study as study, research, trees
from src.forecast.study import years_for
from src.Players.identity import team_id


class UnitTests(unittest.TestCase):
    def test_only_previous_dates_and_pregame_probabilities_count(self):
        home, away = team_id("ATL"), team_id("BOS")
        games = pd.DataFrame(dict(Home="ATL", Away="BOS", Date=["2024-04-01", "2024-01-02"]), index=[4, 2])
        players = pd.DataFrame([dict(Date=day, team=team, pid=str(i), play_probability=float(i != 6))
                                for day in games.Date for team, start in [(home, 1), (away, 11)]
                                for i in range(start, start + 6)])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "units.csv.gz"
            with gzip.open(path, "wt") as f:
                f.write("date,home,away,offense,attackers,defenders,possessions,points\n")
                for date in ["2024-01-01", "2024-01-02"]:
                    f.write(f"{date},{home},{away},{home},1 2 3 4 5,11 12 13 14 15,20,30\n")
                    f.write(f"{date},{home},{away},{away},11 12 13 14 15,1 2 3 4 6,20,18\n")
            actual = active_units.build(games, players, path)
            np.testing.assert_array_equal(actual.loc[4], [0, 0])
            np.testing.assert_allclose(actual.loc[2], [-.5, 2400 / 210])
            swapped = active_units.build(games.assign(Home="BOS", Away="ATL"), players, path)
            np.testing.assert_allclose(swapped, -actual)
            with self.assertRaises(ValueError):
                active_units.build(games, players.assign(play_probability=1.1), path)

    def test_paired_snapshot_and_width_control(self):
        rows, x = research.frozen()
        units = active_units.load(rows)
        with self.assertRaises(ValueError):
            active_units.load(rows.iloc[::-1].reset_index(drop=True))
        frames = study.designs(x, units)
        self.assertEqual(frames["raw"].shape, frames["zeros"].shape)
        self.assertEqual(frames["raw"].shape[1], frames["none"].shape[1] + 5)
        self.assertFalse(frames["zeros"].iloc[:, -5:].to_numpy().any())
        self.assertEqual(frames["adjusted"].shape, frames["zeros2"].shape)
        self.assertFalse(frames["zeros2"].iloc[:, -2:].to_numpy().any())
        table = study.signals(rows, frames)
        self.assertNotIn("2025", table)
        self.assertEqual(len(table), 9)
        self.assertTrue(all("Score" not in frame and "Home-Team-Win" not in frame for frame in frames.values()))

    def test_training_only_residuals(self):
        training = np.random.default_rng(1).normal(size=(50, 10))
        held = training[:3].copy()
        a, b = study.residualize(training, held)
        other, changed = study.residualize(training, held + 100)
        np.testing.assert_array_equal(a, other)
        np.testing.assert_allclose(a[:3], b)
        np.testing.assert_array_equal(b[:, :5], held[:, :5])
        self.assertFalse(np.array_equal(changed, b))


class ExperimentTests(unittest.TestCase):
    def test_maximin_ignores_later_profits_and_synthetic_controls(self):
        records = []
        for name, gains in {"stable": [3, 4, -100], "fragile": [20, -1, 500],
                            "zeros": [50, 60, 50], "tiny": [35, 31, 32]}.items():
            for t, gain in enumerate(gains, 2023):
                records.append(dict(name=name, group=name, period=t, floor=gain, loss=.58,
                                    gain=.0001, bets=1 if name == "tiny" else 60))
        self.assertEqual(study.select(pd.DataFrame(records)), "stable")
        with self.assertRaises(ValueError):
            study.select(pd.DataFrame(records).query("period != 2023"))

    def test_development_training_and_calibration_exclude_future_labels(self):
        rows, x = research.frozen()
        # Use a small sample of both classes per year. Replace only later outcomes.
        idx = rows.groupby(years_for(rows)).head(20).index
        x = x.loc[idx]
        rows = rows.loc[idx].copy()
        past = rows.Date < "2025-10-01"

        def mock(a, y, b, prior, test, settings, regression):
            self.assertLessEqual(len(y), 60)
            return np.asarray(test) + .01 * (np.mean(y) - .5)

        with patch.object(trees, "predict_variant", side_effect=mock), patch.dict(
                study.CONFIGS, {"xgb": {"xgb-3": trees.CONFIGS["xgb-3"]}}):
            first = study.develop(rows, {"none": x}, "xgb")
            rows.loc[~past, "Home-Team-Win"] = 1 - rows.loc[~past, "Home-Team-Win"]
            pd.testing.assert_frame_equal(first, study.develop(rows, {"none": x}, "xgb"))

    def test_no_target_year_calibration_and_damping_uses_market(self):
        rows, _ = research.frozen()
        years = years_for(rows)
        members = pd.DataFrame({"a": rows.fair + .01, "b": rows.fair - .01})
        members = members[years >= 2024]
        observed = study.calibrated(rows, members, study.TEST, True)
        direct = study.calibrated(rows, members, study.TEST, False)
        np.testing.assert_allclose(observed, direct)
        y = rows["Home-Team-Win"].copy()
        rows.loc[years >= 2025, "Home-Team-Win"] = 1 - y
        flipped = study.calibrated(rows, members, study.TEST, True)
        use = years.loc[observed.index].eq(2025)
        np.testing.assert_allclose(observed[use], flipped[use])

    def test_pick_changes_preserve_total_units(self):
        base = pd.DataFrame(dict(Date=["a", "b", "c"], Home="ATL", Away="BOS", ML_Home=-110,
                                 ML_Away=100, fair=.5, probability=.55, pick=["pass", "home", "away"],
                                 units=[0, -1, 1], **{"Home-Team-Win": [0, 0, 0]}))
        changed = base.assign(pick=["away", "away", "pass"], units=[1, 1, 0])
        delta = compare(base, changed)
        self.assertEqual((delta["added"], delta["removed"], delta["net_change"]), (2, 2, 2))
        self.assertEqual(delta["added_units"] - delta["removed_units"], delta["net_change"])
        with self.assertRaises(ValueError):
            compare(base, changed.assign(ML_Away=110))
