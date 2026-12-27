"""Synthetic NBA results exercise strict, date-ordered player history."""
from datetime import date, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.forecast.rotation import build_rotation


class RotationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "players.sqlite"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE player_game_logs (
                GAME_DATE, GAME_ID, TEAM_ID, SEASON, PLAYER_ID, MIN, PTS, FGA, FTA,
                AST, TOV, PLUS_MINUS, SOURCE);
            CREATE TABLE player_game_finals (game_id PRIMARY KEY);
        """)
        self.day = date(2025, 11, 1)

    def add(self, i, *, source="nba", validated=True, season="2025-26", replace=False, away="ATL"):
        when = (self.day + timedelta(days=i)).isoformat()
        if validated:
            self.db.execute("INSERT INTO player_game_finals VALUES (?)", (i,))
        for team, size in [("BOS", 5), (away, 6)]:
            for j in range(size):
                pid = team + str(j)
                if replace and pid == "BOS0":
                    pid = "reserve"
                self.db.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (when, i, team_id(team), season, pid, 240 / size,
                                 45 if pid == "BOS0" else 15, 12, 4, 3, 2, 2 if team == "BOS" else -2, source))
        self.db.commit()

    def rows(self, *offsets):
        return pd.DataFrame(dict(Date=[str(self.day + timedelta(days=i)) for i in offsets],
                                 Home="Boston Celtics", Away="ATL"))

    def test_skips_missing_unvalidated_and_external_data(self):
        rows = self.rows(6)
        path = self.path.with_name("absent.sqlite")
        x, _ = build_rotation(rows, path)
        self.assertFalse(path.exists())
        self.assertTrue((x == 0).all().all())
        for i in range(4):
            self.add(i)
        self.add(4, validated=False)
        self.add(5, source="espn")
        x, _ = build_rotation(rows, self.path)
        self.assertTrue((x == 0).all().all())
        self.add(6, away="MIA")
        x, _ = build_rotation(self.rows(7), self.path)
        self.assertEqual(x.rot_covered[0], 0)
        self.assertEqual(x.rot_coverage_gap[0], 1)
        self.assertTrue((x.iloc[0, 2:] == 0).all())

    def test_late_mutations_and_row_order(self):
        for i in range(8):
            self.add(i)
        rows = self.rows(8, 5, 6, 4)
        rows.index = [9, 3, 3, 0]
        before, groups = build_rotation(rows, self.path)
        self.assertEqual(before.columns.tolist(), sum(groups.values(), []))
        self.assertEqual(before.index.tolist(), rows.index.tolist())
        self.assertEqual(before.rot_covered.tolist(), [1, 1, 1, 0])
        self.db.execute("UPDATE player_game_logs SET PTS=0 WHERE GAME_ID>=5 AND TEAM_ID=?", (team_id("BOS"),))
        self.db.commit()
        after, _ = build_rotation(rows, self.path)
        pd.testing.assert_frame_equal(before.iloc[[1, 3]], after.iloc[[1, 3]])
        self.assertLess(after.iloc[2].rot_creation, before.iloc[2].rot_creation)
        self.assertLess(after.iloc[0].rot_creation, before.iloc[0].rot_creation)

    def test_workload_orientation_and_absent_target_game(self):
        for i in range(5):
            self.add(i)
        # No box score for this target. Input contains no roster information.
        rows = self.rows(5)
        x, _ = build_rotation(rows, self.path)
        self.assertAlmostEqual(x.rot_minutes_yesterday[0], 8.)
        self.assertAlmostEqual(x.rot_minutes_4d[0], 32.)
        self.assertAlmostEqual(x.rot_top5_share[0], 1 - 5 / 6)
        swapped, _ = build_rotation(rows.assign(Home=rows.Away, Away=rows.Home), self.path)
        np.testing.assert_allclose(x.iloc[:, 1:], -swapped.iloc[:, 1:])

    def test_live_receipt_cutoff_applies_to_sides_and_totals(self):
        for i in range(5):
            self.add(i)
        self.db.execute("ALTER TABLE player_game_logs ADD COLUMN FETCHED_AT")
        self.db.execute("UPDATE player_game_logs SET FETCHED_AT='2025-11-06T17:00:00.000000+00:00'")
        self.db.commit()
        rows = self.rows(5)
        before, _ = build_rotation(rows, self.path, totals=True, observed="2025-11-06T16:59:59Z")
        at, _ = build_rotation(rows, self.path, totals=True, observed="2025-11-06T17:00:00Z")
        self.assertTrue((before == 0).all().all())
        self.assertAlmostEqual(at.rot_minutes_yesterday_sum.iloc[0], 88.)

    def test_role_change_and_season_reset(self):
        for i in range(5):
            self.add(i, replace=i >= 2)
        self.add(6, season="2026-27")
        x, _ = build_rotation(self.rows(5, 7), self.path)
        self.assertAlmostEqual(x.rot_overlap[0], -.2)
        self.assertLess(x.rot_creation_shift[0], 0)
        self.assertEqual(x.rot_covered[1], 0)

    def test_trade_only_affects_rotation_after_observed_move(self):
        for i in range(5):
            self.add(i)
        self.add(5, away="MIA")
        self.db.execute("UPDATE player_game_logs SET PLAYER_ID='ATL0' WHERE PLAYER_ID='MIA0'")
        self.db.commit()
        x, _ = build_rotation(self.rows(5, 6), self.path)
        self.assertAlmostEqual(x.rot_overlap[0], 0)
        # One of Atlanta's six equal-minute players appeared for Miami.
        self.assertAlmostEqual(x.rot_overlap[1], 1 / 6)
        self.assertAlmostEqual(x.rot_top5_share[1], 0)

    def test_rounded_transfer_retires_old_minutes_without_inventing_new_ones(self):
        for i in range(5):
            self.add(i)
        self.add(5, away="MIA")
        self.db.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (str(self.day + timedelta(days=5)), 5, team_id("MIA"), "2025-26",
                         "ATL0", 0, 0, 0, 0, 0, 0, 0, "nba"))
        self.db.commit()
        rows = self.rows(5, 6)
        current, _ = build_rotation(rows, self.path)
        original, _ = build_rotation(rows, self.path, rounded_transfers=False)
        pd.testing.assert_series_equal(current.iloc[0], original.iloc[0])
        self.assertAlmostEqual(current.rot_overlap[1], 1 / 6)
        self.assertAlmostEqual(original.rot_overlap[1], 0.)

    def test_long_gap_neutralizes_stale_rotations(self):
        for i in range(5):
            self.add(i)
        x, _ = build_rotation(self.rows(5, 19), self.path)
        self.assertEqual(x.rot_covered.tolist(), [1, 0])
        self.assertTrue(np.isfinite(x.values).all())


if __name__ == "__main__":
    unittest.main()
