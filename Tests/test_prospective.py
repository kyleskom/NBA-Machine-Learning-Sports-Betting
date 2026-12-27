"""First eligible decisions, confirmation, price timing and immutable enrollment."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src import markets
from src.Players import store
from src.forecast import capture, closing_study, forward_models, prospective as trial


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.con = markets.connect(":memory:")
        self.players = store.connect(":memory:")
        self.addCleanup(self.con.close)
        self.addCleanup(self.players.close)
        capture.initialize(self.con)
        self.now = datetime(2026, 12, 27, 22, tzinfo=timezone.utc)
        self.tip = self.now + timedelta(hours=1)
        self.day = self.now.date()
        self.game = dict(home_team="MIN", away_team="OKC", date=self.tip.isoformat(),
                         status="scheduled", home_ml={"a": -110, "b": -115, "c": -110},
                         away_ml={"a": -110, "b": -105, "c": -110})
        self.spec = dict(started_at=self.now - timedelta(days=1), key="test",
                         cohort={str(self.day): [self.game]}, through="2026-12-25")

    def ingest(self, at, **overrides):
        markets.ingest(self.con, self.day, [dict(self.game, **overrides)], at, scheduled=[self.game])
        return markets.replay(self.con, self.day, at)[0]

    def predictions(self, p):
        with patch.object(forward_models, "inputs", return_value=(
                  pd.DataFrame({"x": [1.]}), pd.DataFrame({"status": ["eligible"]}))), \
             patch.object(forward_models, "predict", return_value=pd.DataFrame([dict.fromkeys(trial.ARMS, p)])):
            return trial.forecasts(self.con, self.spec, Path("."), self.day, None, self.now)[0]

    def test_signal_delayed_fill_closing_proxy_and_final(self):
        game = self.ingest(self.now)
        predictions = self.predictions(.6)
        self.assertAlmostEqual(predictions[game["game_id"]]["fair"], .5)
        trial.record(self.con, self.players, self.spec, self.day, predictions, self.now)
        recheck = self.now + timedelta(seconds=35)
        self.ingest(recheck)
        trial.record(self.con, self.players, self.spec, self.day, {}, recheck)
        self.ingest(self.tip - timedelta(minutes=3))
        at = self.tip + timedelta(hours=3)
        self.ingest(at, status="final", home_score=121, away_score=119)
        trial.record(self.con, self.players, self.spec, self.day, {}, at)
        for stats in trial.status(self.con, self.spec, at)["arms"].values():
            self.assertEqual(stats["forecasts"], 1)
            self.assertEqual(stats["settled"], 1)
            self.assertEqual(stats["closing_pairs"], 1)
            self.assertAlmostEqual(stats["units"], 100 / 110)
            self.assertAlmostEqual(stats["mean_clv"], .5 * (1 + 100 / 110) - 1)
            self.assertLess(stats["model"]["log_loss"], stats["market"]["log_loss"])
        self.assertEqual(trial.grade(self.con, self.spec, trial.ARMS[0], recheck)["closing_pairs"], 0)

    def test_cannot_replace_a_pass_or_count_without_recheck(self):
        self.ingest(self.now)
        initial = self.predictions(.5)
        initial[next(iter(initial))]["models"][trial.ARMS[1]] = .65
        trial.record(self.con, self.players, self.spec, self.day, initial, self.now)
        trial.record(self.con, self.players, self.spec, self.day, self.predictions(.8),
                     self.now + timedelta(seconds=1))
        at = self.tip + timedelta(hours=3)
        self.ingest(at, status="final", home_score=121, away_score=119)
        trial.record(self.con, self.players, self.spec, self.day, {}, at)
        result = trial.status(self.con, self.spec, at)["arms"]
        self.assertEqual(result[trial.ARMS[0]]["signals"], 0)
        self.assertEqual(result[trial.ARMS[1]]["signals"], 1)
        for stats in result.values():
            self.assertEqual(stats["finals"], 1)
            self.assertEqual(stats["settled"], 0)
            self.assertIsNone(stats["roi"])

    def test_no_stale_unenrolled_or_one_book_forecasts(self):
        self.ingest(self.now, home_ml={"a": -110})
        self.assertFalse(self.predictions(.7))
        self.now += timedelta(seconds=1)
        game = self.ingest(self.now)
        forecasts = self.predictions(.7)
        self.assertTrue(forecasts)
        trial.record(self.con, self.players, self.spec, self.day, forecasts, self.now + timedelta(seconds=121))
        self.assertEqual(self.con.execute("SELECT count(*) FROM decisions").fetchone()[0], 0)
        self.assertFalse(trial.eligible(game, self.tip - timedelta(minutes=29), self.spec))
        self.spec["cohort"][str(self.day)] = []
        self.assertFalse(self.predictions(.7))

    def test_rerun_pins_models_and_dates(self):
        def fit(directory):
            (directory / "model").write_text("fixed")
            return dict(files=forward_models.hashes(directory), through="2026-12-25")
        schedule = {self.day + timedelta(days=d): [dict(self.game, date=(self.tip + timedelta(days=d)).isoformat())]
                    for d in range(17)}
        with TemporaryDirectory() as directory, patch.object(trial, "calendar", return_value=schedule), \
             patch.object(trial, "clock", return_value=self.now), patch.object(forward_models, "train", fit):
            base = Path(directory)
            spec = trial.freeze(self.con, base)
            self.assertEqual(len(spec["cohort"]), 14)
            self.assertNotIn(str(self.day), spec["cohort"])
            self.assertEqual(trial.freeze(self.con, base), spec)
            (base / spec["key"] / "model").write_text("edited")
            with self.assertRaisesRegex(ValueError, "Changed"):
                trial.load(self.con, base)

    def test_foreground_schedule_keeps_its_own_jobs_and_skips_elapsed_windows(self):
        before = self.tip - timedelta(hours=6)
        jobs = list(trial.jobs(self.con, self.spec, before))
        self.assertEqual(sum(j.kind == "forward-history" for j in jobs), 1)
        self.assertTrue(all(j.kind.startswith("forward-") and j.day == str(self.day) for j in jobs))
        self.assertIn(self.tip - timedelta(minutes=2), [j.deadline for j in jobs])
        later = list(trial.jobs(self.con, self.spec, self.tip))
        self.assertEqual([j.kind for j in later], ["forward-finals", "forward-finals"])


class PairedTests(unittest.TestCase):
    def test_missing_late_observations_never_count_as_unchanged(self):
        frame = pd.DataFrame(dict(report_out=[2., 5., 6.]))
        changes = pd.DataFrame(dict(late_out=[-2., None, 1.], late_covered=[1, 0, 1]))
        blocks = closing_study.updates(frame, changes, ["late_out"])
        for block in blocks.values():
            self.assertEqual(list(block.index), [0, 2])
        self.assertEqual(blocks["refresh"].report_out.tolist(), [0., 7.])
        self.assertEqual(blocks["early"].report_out.tolist(), [2., 6.])
        self.assertEqual(list(blocks["zeros"]), list(blocks["changes"]))
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            closing_study.updates(frame, changes.iloc[::-1], ["late_out"])
