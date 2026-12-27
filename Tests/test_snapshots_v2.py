import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd

from src.Players.identity import team_id
from src.forecast import live
from src.forecast.calendar_v2 import Appearance, Calendar, Final
from src.forecast.pregame_v2 import Evidence
from src.forecast.snapshots_v2 import audit


HOME, AWAY = team_id("NOP"), team_id("CHA")
SNAPSHOT = "2012-11-03"
PRIOR = Final("first", "2012-11-01", HOME, AWAY, 101, 95, "2012-13", "Regular Season")


class TestSnapshotAudit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "teams.sqlite"
        base = dict(Date=SNAPSHOT, GP=1, MIN=48, FGM=39, FGA=81, FG3M=6,
                    FG3A=19, FTA=22, OREB=10, TOV=15)
        self.home = dict(base, TEAM_ID=HOME, TEAM_NAME="New Orleans Hornets",
                         W=1, L=0, W_PCT=1, PTS=101, PLUS_MINUS=6)
        self.away = dict(base, TEAM_ID=AWAY, TEAM_NAME="Charlotte Bobcats",
                         W=0, L=1, W_PCT=0, PTS=95, PLUS_MINUS=-6)
        self.store(self.home, self.away)

    def store(self, *teams):
        with closing(sqlite3.connect(self.db)) as db:
            pd.DataFrame(teams).to_sql(SNAPSHOT, db, index=False, if_exists="replace")

    def matchup(self, day="2012-11-04"):
        row = dict(Date=day, SnapshotDate=SNAPSHOT, Home="New Orleans Pelicans",
                   Away="Charlotte Hornets")
        for source, suffix in ((self.home, ""), (self.away, ".1")):
            row.update({key + suffix: val for key, val in source.items()
                        if key not in ("TEAM_NAME", "TEAM_ID", "Date")})
        return row

    def check(self, calendar=None, **changes):
        row = {**self.matchup(), **changes}
        return audit(pd.DataFrame([row]), calendar or Calendar([PRIOR]), self.db).iloc[0]

    def test_identity_aliases_partial_snapshot_and_no_target_label_dependency(self):
        first = self.check()
        self.assertEqual(first.snapshot_status, "verified")
        self.assertEqual(first.snapshot_date, SNAPSHOT)
        self.assertEqual(first.home_last_game_date, PRIOR.day)
        self.assertEqual(first.home_expected_gp, 1)
        self.assertEqual(first.away_lag_reason, "none")
        after = Calendar([PRIOR, Final("current", "2012-11-04", HOME, AWAY, 98, 103,
                                       "2012-13", "Regular Season")])
        pd.testing.assert_series_equal(first, self.check(after))
        raw = pd.DataFrame([self.matchup()]).rename(columns={"Home": "TEAM_NAME", "Away": "TEAM_NAME.1"})
        pd.testing.assert_series_equal(first, audit(raw, after, self.db).iloc[0])

    def test_back_to_back_omission_must_match_previous_cumulative_totals(self):
        played = Final("second", SNAPSHOT, HOME, team_id("LAL"), 100, 99,
                       "2012-13", "Regular Season")
        calendar = Calendar([PRIOR, played])
        result = self.check(calendar)
        self.assertEqual(result.snapshot_status, "verified")
        self.assertEqual((result.home_expected_gp, result.home_observed_gp, result.home_gp_lag), (2, 1, 1))
        self.assertEqual(result.home_last_game_id, "first")
        self.assertEqual(result.home_lag_reason, "snapshot_day_excluded")
        self.assertEqual(result.away_gp_lag, 0)
        self.home.update(PTS=100, PLUS_MINUS=1)
        self.store(self.home, self.away)
        failed = self.check(calendar)
        self.assertEqual(failed.snapshot_status, "aggregate_mismatch")
        self.assertIn("PTS", failed.home_mismatch)
        self.assertIsNone(failed.home_last_game_id)

    def test_older_snapshot_does_not_absorb_later_appearance(self):
        neutral = Appearance("neutral", "2012-11-04", AWAY, team_id("BOS"), 93, 95,
                             "2012-13", "Regular Season", None)
        result = self.check(Calendar([PRIOR], [neutral]), Date="2012-11-05")
        self.assertEqual(result.snapshot_age_days, 2)
        self.assertEqual(result.away_expected_gp, 2)
        self.assertEqual(result.away_last_game_date, PRIOR.day)
        self.assertEqual(result.away_lag_reason, "games_after_snapshot")
        self.assertEqual(result.snapshot_status, "verified")

    def test_live_board_uses_the_same_recent_verified_snapshot_as_history(self):
        evidence = Evidence(Calendar([PRIOR]), self.db, {})
        board = [{"home": "NOP", "away": "CHA", "fair": .5, "total": 212.5}]
        # There is no Sunday table. Saturday's verified table is still fresh.
        monday = date(2012, 11, 5)
        live_row = live.match_frame(board, monday, v2=evidence).iloc[0]
        historical = self.check(Date=str(monday))
        self.assertEqual(live_row.SnapshotDate, historical.snapshot_date)
        self.assertEqual(live_row.snapshot_status, "verified")
        with self.assertRaisesRegex(ValueError, "No recent prior"):
            live.match_frame(board, date(2012, 11, 11), v2=evidence)
        # Do not look past a more recent table that fails reconciliation.
        with closing(sqlite3.connect(self.db)) as db:
            pd.DataFrame([self.home, self.away]).assign(Date="2012-11-04", GP=2).to_sql(
                "2012-11-04", db, index=False)
        with self.assertRaisesRegex(ValueError, "gp_ahead_of_calendar"):
            live.match_frame(board, monday, v2=evidence)

    def test_unexplained_lag_or_extra_game_fails_closed(self):
        earlier = Final("second", "2012-11-02", HOME, AWAY, 99, 91,
                        "2012-13", "Regular Season")
        lagged = self.check(Calendar([PRIOR, earlier]))
        self.assertEqual(lagged.snapshot_status, "unexplained_gp_lag")
        ahead = self.check(Calendar())
        self.assertEqual(ahead.snapshot_status, "gp_ahead_of_calendar")
        self.assertIsNone(ahead.home_last_game_date)

    def test_inclusive_snapshot_with_rounded_averages(self):
        # Home scores 301 and concedes 297 across three regular-season games.
        calendar = Calendar([
            PRIOR,
            Final("second", "2012-11-02", HOME, AWAY, 100, 99, "2012-13", "Regular Season"),
            Final("third", SNAPSHOT, HOME, AWAY, 100, 103, "2012-13", "Regular Season"),
        ])
        self.home.update(GP=3, W=2, L=1, W_PCT=.667, PTS=100.3, PLUS_MINUS=1.3)
        self.away.update(GP=3, W=1, L=2, W_PCT=.333, PTS=99, PLUS_MINUS=-1.3)
        self.store(self.home, self.away)
        result = self.check(calendar)
        self.assertEqual(result.snapshot_status, "verified")
        self.assertEqual(result.home_last_game_date, SNAPSHOT)
        self.assertEqual(result.home_gp_lag, 0)
        self.away["W_PCT"] = .334
        self.store(self.home, self.away)
        self.assertEqual(self.check(calendar).away_snapshot_status, "aggregate_mismatch")

    def test_postseason_uses_regular_season_totals_even_after_october_first(self):
        final = Final("last", "2020-08-13", HOME, AWAY, 101, 95, "2019-20", "Regular Season")
        playoff = Final("playoff", "2020-10-04", HOME, AWAY, 98, 102, "2019-20", "Playoffs")
        day = "2020-10-05"
        with closing(sqlite3.connect(self.db)) as db:
            pd.DataFrame([self.home, self.away]).assign(Date=day).to_sql(day, db, index=False)
        result = self.check(Calendar([final, playoff]), Date="2020-10-06", SnapshotDate=day)
        self.assertEqual(result.snapshot_status, "verified")
        self.assertEqual(result.away_last_game_date, final.day)
        self.assertEqual(result.away_expected_gp, 1)

    def test_reject_temporal_and_source_errors_without_reordering(self):
        cases = [
            ("2012-11-04", "2012-11-04", "same_or_future_snapshot"),
            ("2012-11-04", SNAPSHOT, "verified"),
            ("2012-11-04", "2012-11-05", "same_or_future_snapshot"),
            ("2012-11-11", SNAPSHOT, "stale_snapshot"),
            ("2012-11-04", "2012-11-01", "missing_snapshot"),
            ("2012-10-30", "2012-10-28", "out_of_season"),
            ("2012-11-04", "bad", "invalid_date"),
        ]
        frame = pd.DataFrame([dict(self.matchup(day), SnapshotDate=key) for day, key, _ in cases],
                             index=[20, 15, 3, 9, 21, 40, 10])
        original = frame.copy()
        result = audit(frame, Calendar([PRIOR]), self.db)
        pd.testing.assert_frame_equal(original, frame)
        self.assertTrue(frame.index.equals(result.index))
        self.assertEqual(result.snapshot_status.tolist(), [status for _, _, status in cases])

    def test_source_date_team_and_feature_integrity(self):
        self.assertEqual(self.check(**{"FTA.1": 999}).snapshot_status, "snapshot_feature_mismatch")
        self.store(self.home)
        self.assertEqual(self.check().away_snapshot_status, "missing_snapshot_team")
        self.store(self.home, self.away, self.home)
        self.assertEqual(self.check().home_snapshot_status, "ambiguous_snapshot_team")
        self.store(dict(self.home, TEAM_ID=AWAY), self.away)
        self.assertEqual(self.check().snapshot_status, "ambiguous_snapshot_team")
        self.store(self.home, dict(self.away, Date="2012-11-04"))
        self.assertEqual(self.check().away_snapshot_status, "snapshot_date_mismatch")
