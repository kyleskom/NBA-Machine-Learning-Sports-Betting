"""Pregame form must ignore the slot being predicted and all later results."""
from datetime import date, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.forecast.player_form import build_form


class PlayerFormTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history.sqlite"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE player_game_logs (
                GAME_DATE, GAME_ID, TEAM_ID, SEASON, PLAYER_ID, MIN, PTS, FGA, FTA, FG3A, AST, TOV, SOURCE);
            CREATE TABLE player_game_finals (game_id PRIMARY KEY);
        """)
        self.day = date(2023, 12, 1)

    def add(self, i, final=True, source="nba", shift=False, season="2023-24"):
        when = str(self.day + timedelta(days=i))
        if final:
            self.db.execute("INSERT INTO player_game_finals VALUES (?)", (i,))
        for team in ("BOS", "NYK"):
            for player in range(5):
                attempts = 16
                if shift and team == "BOS":
                    attempts += 8 if player == 0 else -2
                # Both teams have an efficient first option. Redistribute
                # attempts on just one team while preserving minutes.
                points = attempts * 1.5 if player == 0 else attempts
                self.db.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (when, i, team_id(team), season, team + str(player), 48, points,
                                 attempts, 0, 4, 4, 2, source))
        self.db.commit()

    def rows(self, *offsets):
        return pd.DataFrame(dict(Date=[str(self.day + timedelta(days=i)) for i in offsets],
                                 Home="BOS", Away="NYK"))

    def test_redistribution_from_shots_not_minutes_and_symmetry(self):
        for i in range(15):
            self.add(i, shift=i >= 10)
        rows = self.rows(10, 15)
        x, groups = build_form(rows, self.path)
        self.assertEqual(x.columns.tolist(), sum(groups.values(), []))
        self.assertAlmostEqual(x.form_redistribution[0], 0.)
        self.assertGreater(x.form_redistribution[1], 0.)
        self.assertGreater(x.form_concentration[1], 0.)
        flipped, _ = build_form(rows.assign(Home="NYK", Away="BOS"), self.path)
        for col in x:
            expected = x[col] if col.endswith("_sum") else -x[col]
            np.testing.assert_allclose(flipped[col], expected)

    def test_older_career_baseline_excludes_recent_shooting(self):
        for i in range(10):
            self.add(i)
        self.db.execute("UPDATE player_game_logs SET PTS=20 WHERE GAME_ID >=4 AND TEAM_ID=?", (team_id("BOS"),))
        self.db.commit()
        x, _ = build_form(self.rows(10), self.path)
        # All players have four older and six recent games. The two
        # career baselines match, leaving only the recent scoring change.
        self.assertAlmostEqual(x.form_scoring[0], 6 * (20 - (24 + 4 * 16) / 5) / (6 * 16 + 60))

    def test_zero_minute_transfer_retires_previous_affiliation_after_game(self):
        for i in range(11):
            self.add(i)
        rows = self.rows(10, 11)
        before, _ = build_form(rows, self.path)
        self.db.execute("UPDATE player_game_logs SET PLAYER_ID='replacement' "
                        "WHERE GAME_ID=10 AND PLAYER_ID='BOS0'")
        self.db.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (str(self.day + timedelta(days=10)), 10, team_id("NYK"), "2023-24", "BOS0",
                         0, 0, 0, 0, 0, 0, 0, "nba"))
        self.db.commit()
        after, _ = build_form(rows, self.path)
        pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])
        # Four players use 5 equal games each, and the replacement uses 1.
        self.assertAlmostEqual(after.form_concentration[1], (4 * 5**2 + 1) / 21**2 - 1/5)

    def test_zero_minutes_keeps_shot_and_assist_without_imputed_time(self):
        for i in range(11):
            self.add(i)
        self.db.execute("UPDATE player_game_logs SET MIN=0, PTS=2, FGA=1, FTA=0, FG3A=0, AST=0, TOV=0 "
                        "WHERE GAME_ID=10 AND PLAYER_ID='BOS0'")
        self.db.commit()
        rows = self.rows(10, 11)
        before, _ = build_form(rows, self.path)
        self.db.execute("UPDATE player_game_logs SET PTS=0, AST=1 WHERE GAME_ID=10 AND PLAYER_ID='BOS0'")
        self.db.commit()
        after, _ = build_form(rows, self.path)
        pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])
        usage = (4 * 18 + 1) / (4 * 18 * 5 + 4 * 18 + 1)
        self.assertAlmostEqual(before.form_scoring[1] - after.form_scoring[1], usage * 2 / (5 * 16 + 1 + 60))
        self.assertAlmostEqual(after.form_playmaking[1] - before.form_playmaking[1], usage * 36 / (5 * 48 + 120))

    def test_current_and_later_results_cannot_revise_pre_tip_features(self):
        for i in range(13):
            self.add(i)
        rows = self.rows(13, 10, 11, 10)
        rows.index = [3, 1, 1, 2]
        x, _ = build_form(rows, self.path)
        self.db.execute("UPDATE player_game_logs SET PTS=30, AST=8, FG3A=8 WHERE GAME_ID>=10 AND TEAM_ID=?",
                        (team_id("BOS"),))
        self.db.commit()
        y, _ = build_form(rows, self.path)
        self.assertTrue(x.index.equals(rows.index))
        pd.testing.assert_frame_equal(x.iloc[[1, 3]], y.iloc[[1, 3]])
        for col in ("form_scoring", "form_playmaking", "form_perimeter"):
            self.assertGreater(y[col].iloc[2], x[col].iloc[2])

    def test_missing_unverified_stale_and_offseason_history_is_neutral(self):
        missing = self.path.with_name("absent.sqlite")
        x, _ = build_form(self.rows(10), missing)
        self.assertFalse(missing.exists())
        self.assertTrue((x == 0.).all().all())
        for i in range(9):
            self.add(i)
        self.add(9, final=False)
        self.add(10, source="other")
        self.add(11)
        self.add(27, season="2024-25")
        x, _ = build_form(self.rows(11, 12, 27, 28), self.path)
        self.assertTrue((x.iloc[[0, 2, 3]] == 0.).all().all())
        self.assertTrue((x.iloc[1] != 0.).any())
