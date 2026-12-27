"""Offline reproduction of saved artifacts, including distinct closing-study cohorts."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from src.forecast import ROOT, baseline_replay as replay, study
from src.Utils.Expected_Value import no_vig


class BaselineReplayTests(unittest.TestCase):
    def test_tracked_baseline_requires_no_untracked_ledgers(self):
        with patch.object(Path, "is_file", return_value=False):
            result = replay.verify_replays(ROOT)
        json.dumps(result, allow_nan=False)
        default = result["default"]
        self.assertEqual(default["status"], "verified")
        self.assertEqual(default["predictions"], "unavailable")
        self.assertEqual(result["closing_study"]["status"], "unavailable")
        self.assertEqual(default["training_start"], "2012-11-02")
        cohorts = result["closing_study"]["cohorts"]
        self.assertEqual(cohorts["all"]["matched"], 1149)
        self.assertEqual(cohorts["paired"]["matched"], 1086)
        self.assertNotIn("metrics", cohorts["all"])
        self.assertEqual(default["tests"]["2025"]["paper"]["units"], -1)
        # Training stopped before the last five evaluation games.
        self.assertLess(default["through"], default["tests"]["2026"]["end"])

    def test_model_or_evaluation_drift_is_identified(self):
        baseline = {"weights": [0.5], "train_end": "2025-06-22", "paper": {"bets": 1}}
        for key, value in [("weights", [0.501]), ("train_end", "2025-06-23"), ("paper", {"bets": 0})]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                replay._check_json(baseline, {**baseline, key: value}, "saved")


class ClosingReplayTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame([
            {"Date": f"{year}-11-0{day}", "Home": "A", "Away": "B", "ML_Home": -170,
             "ML_Away": 150, "fair": no_vig(-170, 150), "Home-Team-Win": day - 1}
            for year in range(2023, 2027) for day in (1, 2)])
        self.covered = self.games.Date.str.endswith("01")
        p = pd.Series([0.4, 0.62] * 4, dtype="float32")
        all_games = self.games.join(study.policy(self.games, p)).assign(
            cohort="all", family="xgb", inputs="early", calibration="platt")
        paired = all_games[self.covered].assign(cohort="paired")
        self.ledger = pd.concat([all_games, paired], ignore_index=True)
        self.ledger["probability"] = self.ledger.probability.astype(float)

    def test_common_dates_preserve_passes_and_exclude_uncovered_games(self):
        scores = replay._rescore(self.games, self.covered, self.ledger)
        later = scores[scores.period.eq("later")].set_index("cohort")
        self.assertEqual(later.games.to_dict(), {"all": 4, "paired": 2})
        self.assertEqual(later.units.to_dict(), {"all": 3, "paired": 3})
        self.assertEqual(later.bets.to_dict(), {"all": 2, "paired": 2})

    def test_drift_is_rejected_even_when_ticket_count_is_unchanged(self):
        for field, value in [("Date", "2023-11-03"), ("ML_Away", 160), ("Home-Team-Win", 1),
                             ("probability", .41), ("ev", .1), ("pick", "home"), ("units", 0)]:
            changed = self.ledger.copy()
            changed.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay._rescore(self.games, self.covered, changed)

    def test_saved_metrics_must_match_their_own_period(self):
        scores = replay._rescore(self.games, self.covered, self.ledger)
        scores.loc[0, "loss"] += .01
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(replay.research, "frozen", return_value=(self.games, None)), \
                patch.object(replay.late_lineups, "load", return_value=pd.DataFrame(
                    {"late_covered": self.covered})), \
                patch.object(pd, "read_csv", side_effect=[self.ledger, scores]), \
                self.assertRaisesRegex(ValueError, "loss"):
            replay._closing_study(ROOT, self.games)

    def test_comparisons_use_only_matched_prices_books_and_winners(self):
        decisions = self.ledger[self.ledger.cohort.eq("all")]
        archive = self.games.assign(Sportsbook="fanduel", Score=210)
        default = archive.join(decisions[["probability", "pick", "units"]]).rename(
            columns={"probability": "home_probability", "pick": "side"})
        default.loc[0, "ML_Away"] = 151
        default.loc[1, "Sportsbook"] = "draftkings"
        default.loc[2, "Home-Team-Win"] = 1
        default.loc[3, "Score"] = 211
        matched = replay._matched(default, archive, decisions)
        for reason in ("price_mismatch", "book_mismatch", "winner_mismatch", "different_totals"):
            self.assertEqual(matched[reason], 1)
        self.assertTrue(matched["policy_compatible"])
        self.assertEqual(matched["matched"], 5)
        self.assertEqual(matched["metrics"]["default"]["games"], 5)
        self.assertEqual(matched["metrics"]["xgb/early/platt"]["units"], 3.)
        incompatible = replay._matched(default, archive, decisions.assign(units=0.))
        self.assertFalse(incompatible["policy_compatible"])
        self.assertNotIn("metrics", incompatible)
        with self.assertRaises(ValueError):
            replay._matched(pd.concat([default, default]), archive, decisions)
