"""Public fixtures exercising the v2 historical, live and forward contracts."""
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.Players import store
from src.Players.identity import team_id
from src.Players.reports import availability_as_of, import_report
from src.forecast import ROOT, features, forward_models, live, pregame_v2, repair, train
from src.forecast.calendar_v2 import Calendar, Final


DAY = date(2023, 10, 26)
CUTOFF = datetime.fromisoformat("2023-10-26T22:30:00+00:00")
PRIOR = [
    Final("den", "2023-10-24", team_id("DEN"), team_id("LAL"), 119, 107, "2023-24", "Regular Season"),
    Final("gsw", "2023-10-24", team_id("GSW"), team_id("PHX"), 104, 108, "2023-24", "Regular Season"),
]
GAME = Final("lal", str(DAY), team_id("LAL"), team_id("PHX"), 100, 95, "2023-24", "Regular Season")


def evidence(games, fixtures=(), observed=None):
    calendar = Calendar(games)
    return pregame_v2.Evidence(calendar, ROOT / "Data/TeamData.sqlite",
                                pregame_v2.uncertain_dates(calendar, fixtures), observed)


class PregameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, _ = train.historical()
        cls.lakers = rows[rows.Date.eq(str(DAY)) & rows.Home.eq("Los Angeles Lakers")].copy()
        cls.thunder = rows[rows.Date.eq("2025-01-02") & rows.Home.eq("Oklahoma City Thunder")].copy()
        row = cls.lakers.iloc[0]
        cls.board = [dict(home="LAL", away="PHX", home_odds=row.ML_Home, away_odds=row.ML_Away,
                          fair=row.fair, total=row.OU, observed=CUTOFF.isoformat(),
                          tip=(CUTOFF + timedelta(hours=2)).isoformat())]

    def test_no_book_on_prior_date_and_offline_live_feature_equality(self):
        original = self.lakers.copy()
        calendar = evidence([*PRIOR, GAME])
        candidate, _ = calendar.prepare(original, labels=True)
        frame = live.match_frame(self.board, DAY, v2=evidence(PRIOR, observed=CUTOFF))
        self.assertEqual((frame["Days-Rest-Home"][0], frame["Days-Rest-Away"][0]), (2, 2))
        self.assertEqual(frame.HomePrevious[0], "2023-10-24")
        pd.testing.assert_frame_equal(features.build(candidate).reset_index(drop=True), features.build(frame),
                                      check_exact=True)
        pd.testing.assert_frame_equal(original, self.lakers)
        self.assertNotIn("Score", frame)

    def test_wrong_score_and_total_grade_replaced_together(self):
        game = Final("okc", "2025-01-02", team_id("OKC"), team_id("LAC"),
                     116, 98, "2024-25", "Regular Season")
        prior = replace(game, game_id="prior", day="2024-12-31")
        verified = pd.DataFrame({"snapshot_status": ["verified"]}, index=self.thunder.index)
        with patch.object(pregame_v2.snapshots_v2, "audit", return_value=verified):
            result, log = evidence([prior, game]).prepare(self.thunder, labels=True)
            row = result.iloc[0]
            self.assertEqual(log.iloc[0].original_Score, 217)
            self.assertEqual((row.Score, row.Points, row.Win_Margin, row.OU, row["OU-Cover"]),
                             (214, 214, 18, 215, 0))
            push = self.thunder.assign(OU=214)
            self.assertEqual(evidence([prior, game]).prepare(push, labels=True)[0].iloc[0]["OU-Cover"], 2)

    def test_unresolved_schedule_can_only_exclude_and_never_create_a_game(self):
        dates = [("2023-10-25", "LAL", "DAL"), ("2023-10-27", "PHX", "BOS")]
        source = evidence([*PRIOR, GAME], dates)
        candidate, log = source.prepare(self.lakers, labels=True)
        self.assertTrue(candidate.empty)
        self.assertIn("unresolved appearance", log.iloc[0].status)
        self.assertEqual(log.iloc[0].HomePrevious, "2023-10-24")
        self.assertEqual(source.prior("LAL", "2023-10-27"), ("2023-10-26", 1, None))
        with self.assertRaisesRegex(ValueError, "Unverified"):
            live.match_frame(self.board, DAY, v2=source)
        no_final, log = evidence(PRIOR).prepare(self.lakers, labels=True)
        self.assertTrue(no_final.empty)
        self.assertEqual(log.iloc[0].status, "missing verified final")

    def test_later_results_starters_and_injuries_cannot_change_the_earlier_decision(self):
        # A small fixed model makes any change in the live vector observable.
        bundle = dict(version=2, through="2023-10-23", data_sha256="abc",
                      moneyline=dict(name="moneyline", columns=features.MONEY, mean=[0.]*10,
                                     scale=[1.]*10, weights=[.01]*11),
                      totals=dict(name="intercept", columns=[], mean=[], scale=[], weights=[.03]))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "players.sqlite"
            with closing(store.connect(path)) as db:
                def replay(games):
                    source = evidence(games, observed=CUTOFF)
                    frame = live.match_frame(self.board, DAY, v2=source)
                    predictions = live.forecast(self.board, DAY, bundle, v2=source)
                    fixture = pd.DataFrame([dict(Date=str(DAY), Home="LAL", Away="PHX",
                                                 tip=CUTOFF + timedelta(hours=2))])
                    _, reports = forward_models.inputs(fixture, DAY, path, CUTOFF, v2=source)
                    status = availability_as_of(db, str(DAY), CUTOFF, CUTOFF + timedelta(hours=2))
                    return features.build(frame), predictions, reports.status.tolist(), status

                before = replay(PRIOR)
                for kind, provider, status in (("lineups", "nba_daily_lineups", "confirmed"),
                                              ("injuries", "nba_official_pdf", "out")):
                    players = [dict(team="LAL", player_id=f"nba:{i}", status=status) for i in range(1, 6)]
                    report = dict(game_date=str(DAY), published_at=CUTOFF - timedelta(minutes=1),
                                  records=players, complete_teams=["LAL"],
                                  _artifact=dict(content=kind.encode(), source_url="fixture", parser_version="1"))
                    import_report(db, report, kind, provider, CUTOFF + timedelta(seconds=1))
                self.assertNotEqual(before[3], availability_as_of(
                    db, str(DAY), CUTOFF + timedelta(minutes=1), CUTOFF + timedelta(hours=2)))
                later = replace(GAME, day="2023-10-28", home_points=155, game_id="later")
                after = replay([*PRIOR, GAME, later])
                pd.testing.assert_frame_equal(before[0], after[0], check_exact=True)
                self.assertEqual(before[1:], after[1:])
                self.assertEqual(before[2], ["missing or stale report"])
                self.assertEqual(before[1][0]["decision"], "PASS")
                with self.assertRaisesRegex(ValueError, "receipt-timed"):
                    live.forecast(self.board, DAY, bundle, v2=evidence(PRIOR))
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    live.forecast(self.board, DAY, bundle)
                for change in (dict(observed=(CUTOFF + timedelta(seconds=1)).isoformat()),
                               dict(tip=CUTOFF.isoformat()), dict(fair=.9)):
                    with self.assertRaisesRegex(ValueError, "Inconsistent v2"):
                        live.forecast([dict(self.board[0], **change)], DAY, bundle,
                                      v2=evidence(PRIOR, observed=CUTOFF))

    def test_no_training_on_mismatched_prices_or_wrong_bundle_version(self):
        corrected, _ = evidence([*PRIOR, GAME]).prepare(self.lakers, labels=True)
        with self.assertRaisesRegex(ValueError, "different prices"):
            repair.matched(self.lakers, corrected.assign(ML_Home=-220), 0, DAY)
        with self.assertRaisesRegex(ValueError, "version"):
            train.train(corrected, 0, DAY)
        with self.assertRaisesRegex(ValueError, "version"):
            train.train(self.lakers, 0, DAY, version=2)
        matrix = features.build(corrected)
        matrix.attrs["feature_version"] = 2
        with self.assertRaisesRegex(ValueError, "feature version"):
            forward_models.predict(None, {"columns": list(matrix)}, matrix, corrected.fair)

    def test_v2_training_hash_survives_numeric_export_of_raw_prices(self):
        corrected, _ = evidence([*PRIOR, GAME]).prepare(self.lakers, labels=True)
        matrix = features.build(corrected)
        raw = corrected.assign(ML_Away="+210\xa0")
        numeric = raw.astype({"ML_Home": float, "ML_Away": float})
        self.assertEqual(train.input_hash(raw, matrix, 2), train.input_hash(numeric, matrix, 2))
        self.assertNotEqual(train.input_hash(raw, matrix, 1), train.input_hash(numeric, matrix, 1))

    def test_forward_rejects_conflicting_history_instead_of_shortening_rest(self):
        games = self.lakers.reset_index(drop=True)
        source = evidence(PRIOR, observed=CUTOFF)
        audit = games[train.KEY].assign(status="eligible", home_gap=1, away_gap=2)
        extra = pd.DataFrame({"report_out": [0.]})
        with patch.object(forward_models.availability, "build_reports", return_value=(extra, audit, None, None)):
            matrix, checks = forward_models.inputs(games, DAY, None, CUTOFF, v2=source)
            self.assertTrue(matrix.empty)
            self.assertEqual(checks.status.tolist(), ["unverified player history"])
            with self.assertRaisesRegex(ValueError, "receipt cutoff"):
                forward_models.inputs(games, DAY, None, CUTOFF + timedelta(seconds=1), v2=source)

    def test_missing_local_evidence_and_unsafe_output_fail_without_creating_a_database(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaisesRegex(ValueError, "run name"):
                repair.run(root, "../foreign")
            with self.assertRaisesRegex(ValueError, "Missing local verified"):
                repair.run(root, "test")
            self.assertFalse((root / "Data").exists())
