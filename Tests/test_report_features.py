"""Self-contained afternoon replay fixtures. No network or historical archive."""
from datetime import date, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.backfill_injury_reports import recover, slots
from src.Players.http import FeedError
from src.Players.identity import team_id
from src.Players.reports import import_report
from src.Players.store import connect
from src.forecast import availability as av
from src.forecast import injuries


class TestReplay(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.reports = Path(folder.name) / "reports.sqlite"
        self.players = Path(folder.name) / "players.sqlite"
        self.db = connect(self.reports)
        self.addCleanup(self.db.close)
        self.logs = sqlite3.connect(self.players)
        self.addCleanup(self.logs.close)
        self.logs.executescript("""
        CREATE TABLE player_game_logs (GAME_ID, GAME_DATE, TEAM_ID, SEASON, PLAYER_ID, PLAYER_NAME,
                                        MIN, PTS, AST, FG3A, SOURCE, DID_NOT_PLAY);
        CREATE TABLE player_game_finals(game_id PRIMARY KEY);
        """)
        self.h, self.a = team_id("BOS"), team_id("NYK")
        self.day = date(2025, 11, 14)
        self.rows = pd.DataFrame([dict(Date=str(self.day), Home="BOS", Away="NYK")], index=[47])
        self.schedule = self.rows.assign(tip=pd.Timestamp("2025-11-15T00:00:00Z"))
        for i in range(6):
            self.logs.execute("INSERT INTO player_game_finals VALUES (?)", (i,))
            for team in (self.h, self.a):
                for pid in range(8):
                    self.logs.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                      (i, str(self.day - timedelta(days=i)), team, "2025-26",
                                       f"{team}-{pid}", f"Player {pid}", 30, 21 - pid, pid, pid, "nba", 0))
        self.logs.commit()

    def payload(self, status="Out", minute="30"):
        return dict(game_date=str(self.day), published_at=f"2025-11-14T16:{minute}:03-05:00",
                    complete_teams=[self.h, self.a], records=[
                        dict(team_id=self.h, player_name="Player 1", status=status),
                        dict(team_id=self.a, player_name="Player 2", status="Available")],
                    _artifact=dict(content=b"fixture", source_url="test", parser_version="test"))

    def save(self, status="Out", minute="30"):
        import_report(self.db, self.payload(status, minute), "injuries", "nba_official_pdf",
                      "2026-12-25T22:00:00Z")

    def build(self):
        return av.build_reports(self.rows, self.schedule, self.players, self.reports)

    def test_late_revision_and_target_game_cannot_change_inputs(self):
        self.save()
        before, audit, errors, known = self.build()
        self.assertEqual(before.loc[47, "report_out"], 30.)
        self.assertEqual(audit.iloc[0].matched, 2)
        self.assertTrue((audit.published < audit.cutoff).all())
        self.assertTrue((audit.cutoff < audit.fetched).all())
        self.assertAlmostEqual(errors.baseline_error.sum(), 0)
        self.assertAlmostEqual(errors.adjusted_error.sum(), 60)
        self.save("Available", "45")
        self.logs.execute("UPDATE player_game_logs SET MIN=0,PTS=0 WHERE GAME_ID=0 AND PLAYER_NAME='Player 1'")
        self.logs.commit()
        after, _, revised, roster = self.build()
        pd.testing.assert_frame_equal(before, after)
        pd.testing.assert_frame_equal(known.drop(columns="actual"), roster.drop(columns="actual"))
        self.assertGreater(revised.baseline_error.sum(), 0)
        self.assertTrue((roster.groupby("team").adjusted.sum().round(6) == 240).all())

    def test_minutes_do_not_replace_the_next_slates_decision_time(self):
        self.save()
        day = self.day + timedelta(days=1)
        payload = self.payload()
        payload.update(game_date=str(day), published_at=f"{day}T16:30:02-05:00")
        import_report(self.db, payload, "injuries", "nba_official_pdf", "2026-12-25T22:00:00Z")
        self.rows.loc[48] = [str(day), "BOS", "NYK"]
        self.schedule.loc[48] = [str(day), "BOS", "NYK", pd.Timestamp("2025-11-16T00:00:00Z")]
        extra, audit, _, known = self.build()
        self.assertEqual(extra.index.tolist(), [47, 48])
        self.assertEqual(audit.status.tolist(), ["eligible", "eligible"])
        self.assertEqual(audit.cutoff.iloc[1], "2025-11-15T21:45:00.000000+00:00")
        self.assertEqual(known.groupby("Date").actual.count().to_dict(),
                         {str(self.day): 16, str(day): 0})
        self.assertTrue((known.actual.dropna() == 30.).all())

    def test_early_and_ambiguous_tips_and_missing_reports(self):
        self.save()
        early = self.schedule.assign(tip=pd.Timestamp("2025-11-14T22:14:59Z"))
        self.schedule = pd.concat([self.schedule, early])
        self.assertTrue(self.build()[0].empty)
        self.schedule = early
        self.assertTrue(self.build()[0].empty)
        self.db.execute("UPDATE player_report_snapshots SET published_at=NULL")
        self.db.commit()
        with self.assertRaises(ValueError):
            self.build()

    def test_stored_injuries_require_the_same_eastern_publication_and_tip_window(self):
        data = self.rows.assign(published="2025-11-14T16:30:00-05:00",
                                cutoff="2025-11-14T21:45:00Z", tip="2025-11-15T00:00:00Z")
        data[injuries.COLUMNS] = 0.
        data.to_sql(injuries.TABLE, self.db, index=False)
        self.assertEqual(len(injuries.attach(self.rows, self.reports)), 1)
        for field, value in [
                ("published", "2025-11-14T16:46:00-05:00"),  # later despite sorting earlier
                ("published", "2025-11-14T16:29:59-05:00"),
                ("cutoff", "2025-11-14T21:45:00"),  # missing zone
                ("cutoff", "2025-11-14T22:00:00Z"),
                ("tip", "2025-11-14T22:14:59Z"),
                ("tip", "2025-11-15T06:00:00Z")]:
            with self.subTest(field=field, value=value):
                data.assign(**{field: value}).to_sql(injuries.TABLE, self.db, if_exists="replace", index=False)
                with self.assertRaises(ValueError):
                    injuries.attach(self.rows, self.reports)

    def test_unlisted_team_not_assumed_healthy(self):
        self.save()
        self.db.execute("UPDATE player_report_snapshots SET complete_teams='[]'")
        self.db.commit()
        frame, audit, *_ = self.build()
        self.assertTrue(frame.empty)
        self.assertEqual(audit.iloc[0].status, "incomplete report")

    def test_distribution_caps_and_missed_players(self):
        self.assertIsNone(av.allocate([1.] * 4, [48.] * 4))
        result = av.allocate([9, 1, 1, 1, 1, 1], [12, 48, 48, 48, 48, 48])
        np.testing.assert_allclose(result, [12] + [45.6] * 5)
        errors = av.minute_errors({"a": 20, "c": 20}, {"a": 40}, {"a": 25, "b": 15})
        self.assertEqual(errors, dict(players=3, baseline_error=40, adjusted_error=40))

    def test_legacy_filename_timing_and_cache(self):
        slot, urls = slots(self.day)
        self.assertTrue(urls[0].endswith("_04PM.pdf"))
        self.assertTrue(urls[1].endswith("_04_30PM.pdf"))
        payload = self.payload()
        payload["published_at"] = slot + timedelta(seconds=3)
        with patch("scripts.backfill_injury_reports.nba.get_bytes", return_value=(b"raw", {})) as fetch, \
                patch("scripts.backfill_injury_reports.nba.parse_pdf", return_value=payload):
            self.assertEqual(recover(self.db, self.day)["status"], "saved")
            self.assertEqual(recover(self.db, self.day)["status"], "cached")
            self.assertEqual(fetch.call_count, 1)
        with patch("scripts.backfill_injury_reports.nba.get_bytes", side_effect=FeedError("Offline")):
            with self.assertRaises(FeedError):
                recover(self.db, self.day - timedelta(days=1))

    def test_live_uses_quote_cutoff_and_matches_archive_features(self):
        self.logs.execute("ALTER TABLE player_game_logs ADD COLUMN FETCHED_AT TEXT")
        self.logs.execute("UPDATE player_game_logs SET FETCHED_AT='2025-11-14T14:00:00.000000+00:00'")
        self.logs.commit()
        decision = pd.Timestamp("2025-11-14T21:45:00Z")

        def live(at=decision):
            return av.build_reports(self.rows, self.schedule, self.players, self.reports, observed=at)

        self.save()
        self.assertTrue(live()[0].empty)  # downloaded the following season
        import_report(self.db, self.payload(), "injuries", "nba_official_pdf", "2025-11-14T21:31:00Z")
        historical = self.build()[0]
        extra, info, errors, players = live()
        pd.testing.assert_frame_equal(historical, extra)
        self.assertTrue(errors.empty and players.empty)
        self.assertEqual(info.iloc[0].status, "eligible")
        self.assertTrue(live(decision + timedelta(hours=1))[0].empty)
        self.logs.execute("UPDATE player_game_logs SET FETCHED_AT='2025-11-14T22:00:00.000000+00:00'")
        self.logs.commit()
        self.assertTrue(live()[0].empty)

    def test_injury_forecast_applies_per_game_and_preserves_missing_total(self):
        import json
        from src.forecast.features import SCHEMAS
        from src.forecast.train import signal

        def model(name):
            cols = SCHEMAS[name]
            return dict(name=name, columns=cols, mean=[0.] * len(cols), scale=[1.] * len(cols),
                        weights=[.35] + [0.] * len(cols))

        path = self.players.parent / "forecast.json"
        bundle = dict(version=1, through="2025-11-13", data_sha256="abc",
                      moneyline=model("injury_moneyline"), totals=model("injury_total"))
        path.write_text(json.dumps(bundle))
        row = dict(home="BOS", away="NYK", observed="2025-11-14T21:45:00Z", tip="2025-11-15T00:00:00Z",
                   total=None, home_odds=-110, away_odds=-110, model="control", decision="PASS",
                   home_probability=.5, over_probability=None)
        frame = pd.DataFrame({"Days-Rest-Home": [1, 1], "Days-Rest-Away": [1, 1]})
        info = pd.DataFrame([dict(status="eligible", home_gap=1, away_gap=1, published="published",
                                  fetched="fetched", matched=2, digest="test"),
                             dict(status="missing report")])
        extra = pd.DataFrame(0., index=[0], columns=injuries.COLUMNS)
        inputs = pd.DataFrame(0., index=[0], columns=SCHEMAS["injury_moneyline"])
        with patch.object(av, "build_reports", return_value=(extra, info, None, None)), \
                patch.object(injuries, "inputs", return_value=inputs):
            first, second = injuries.apply([row, row], frame, self.day, path=self.players, bundle_path=path)
            self.assertGreater(first["home_probability"], .5)
            self.assertEqual(first["paper_side"], signal(first["home_probability"], -110, -110))
            self.assertIsNone(first["over_probability"])
            self.assertEqual(first["decision"], "PASS")
            self.assertEqual(second, dict(row, injury_status="missing report"))
            frame.loc[0, "Days-Rest-Home"] = 0
            stale = injuries.apply([row, row], frame, self.day, path=self.players, bundle_path=path)
            self.assertEqual(stale[0]["model"], "control")
        path.write_text(json.dumps(dict(bundle, through=str(self.day))))
        with self.assertRaisesRegex(ValueError, "cutoff"):
            injuries.apply([row], frame, self.day, path=self.players, bundle_path=path)
