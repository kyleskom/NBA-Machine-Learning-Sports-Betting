"""Offline date-boundary checks for the reconstructed totals matrix."""
from datetime import date, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.forecast.candidates import extend
from src.forecast.features import TOTAL, build
from src.forecast.total_features import build_totals


class TotalFeaturesTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "box.sqlite"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE player_game_logs (
                GAME_DATE, GAME_ID, TEAM_ID, SEASON, PLAYER_ID, MIN, PTS, FGA, FTA, AST, TOV,
                PLUS_MINUS, SOURCE, OPPONENT_TEAM_ID, HOME_AWAY, FGM, FG3M, OREB, DREB);
            CREATE TABLE player_game_finals (game_id PRIMARY KEY, OVERTIMES);
        """)
        self.day = date(2025, 11, 1)

    def add(self, i, source="nba", final=True):
        day = str(self.day + timedelta(days=i))
        if final:
            self.db.execute("INSERT INTO player_game_finals VALUES (?,0)", (i,))
        for side, team, opp, size in [("HOME", "BOS", "ATL", 5), ("AWAY", "ATL", "BOS", 6)]:
            for pid in range(size):
                self.db.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (day, i, team_id(team), "2025-26", team + str(pid), 240 / size,
                                 20, 16, 4, 4, 2, 0, source, team_id(opp), side, 8, 2, 2, 6))
        self.db.commit()

    def rows(self, *days):
        rows = pd.DataFrame({"Date": [str(self.day + timedelta(days=i)) for i in days],
                             "Home": "BOS", "Away": "ATL", "Days-Rest-Home": 1, "Days-Rest-Away": 2,
                             "fair": .5, "OU": 220, "Score": 210, "Win_Margin": 10,
                             "ML_Home": -110, "ML_Away": -110})
        stats = dict(GP=10, MIN=48, FGM=40, FGA=90, FG3M=12, FG3A=30, FG3_PCT=.4, FTA=20,
                     FT_PCT=.8, AST=22, STL=7, BLK=8, OREB=10, DREB=35, TOV=12,
                     W_PCT=.5, PTS=108, PLUS_MINUS=0)
        for suffix in ("", ".1"):
            for k, v in stats.items():
                rows[k + suffix] = v
        return rows

    def features(self, rows):
        x = extend(rows, build(rows))
        x["spread_gap"] = -1.
        return build_totals(rows, x, self.path)

    def test_totals_and_workload_are_sums_and_inputs_are_explicit(self):
        for i in range(5):
            self.add(i)
        rows = self.rows(5)
        features, groups = self.features(rows)
        self.assertEqual(features.columns.tolist(), sum(groups.values(), []))
        pd.testing.assert_frame_equal(features[TOTAL], build(rows)[TOTAL].astype(float))
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        self.assertEqual(features.rest_sum[0], 3.)
        self.assertAlmostEqual(features.expected_points_gap[0], -4.)
        self.assertAlmostEqual(features.rot_minutes_yesterday_sum[0], 48 + 40)
        self.assertAlmostEqual(features.rot_minutes_4d_sum[0], 4 * (48 + 40))
        self.assertAlmostEqual(features.rot_top5_share_sum[0], 1 + 5 / 6)
        reversed_sides = rows.assign(Home="ATL", Away="BOS")
        pd.testing.assert_frame_equal(features, self.features(reversed_sides)[0])

    def test_current_and_future_game_mutations_are_excluded(self):
        for i in range(8):
            self.add(i)
        rows = self.rows(7, 4, 5, 6)
        rows.index = [18, 5, 1, 2]
        before, _ = self.features(rows)
        self.db.execute("UPDATE player_game_logs SET FGM=5, PTS=12 WHERE GAME_ID>=5")
        self.db.commit()
        rows.loc[rows.Date >= str(self.day + timedelta(days=5)), "Score"] = 180
        after, _ = self.features(rows)
        pd.testing.assert_frame_equal(before.loc[[5, 1]], after.loc[[5, 1]])
        self.assertGreater(before.rot_creation_sum[2], after.rot_creation_sum[2])
        self.assertGreater(before.match_efg_sum[2], after.match_efg_sum[2])
        self.assertGreater(before.ou_surprise[2], after.ou_surprise[2])

    def test_missing_unvalidated_or_non_nba_data(self):
        for i in range(4):
            self.add(i)
        self.add(4, source="other")
        self.add(5, final=False)
        rows = self.rows(6)
        features, _ = self.features(rows)
        self.assertEqual(features.rot_covered[0], 0.)
        self.path = self.path.with_name("missing.sqlite")
        features, groups = self.features(rows)
        self.assertFalse(self.path.exists())
        self.assertTrue((features[groups["Matchup"] + groups["Player workload"]] == 0).all().all())
