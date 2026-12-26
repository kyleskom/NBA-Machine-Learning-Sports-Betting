import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.forecast.situations import build_situations


def sample(*rows):
    return pd.DataFrame(rows, columns=["Date", "Home", "Away", "Win_Margin"])


class SituationsTest(unittest.TestCase):
    def test_schedule_direction_and_density(self):
        rows = sample(("2025-12-01", "LAL", "BOS", 10),
                      ("2025-12-02", "DEN", "BOS", -1),
                      ("2025-12-05", "BOS", "CHI", 1),
                      ("2025-12-10", "BOS", "NYK", 5))
        x, groups = build_situations(rows, None)
        self.assertTrue(np.isfinite(x).all().all())
        self.assertEqual(list(x), sum(groups.values(), []))
        self.assertTrue((x.iloc[0] == 0).all())
        self.assertLess(x.short_trip_km[1], -1000)
        self.assertEqual(x.east_shift[1], -1)
        self.assertEqual(x.altitude_arrival[1], -1)
        self.assertEqual(x.road_games_6d[1], -1)
        self.assertEqual(x.games_3d[2], 1)
        self.assertEqual(x.games_6d[2], 2)
        self.assertEqual(x.short_trip_km[3], 0)
        self.assertEqual(x.games_6d[3], 1)
        self.assertTrue((x[groups["Matchup"]] == 0).all().all())

    def test_same_day_and_later_results_cannot_change_earlier_state(self):
        rows = sample(("2025-12-02", "DEN", "BOS", -1),
                      ("2025-12-01", "LAL", "BOS", 10),
                      ("2025-12-03", "BOS", "CHI", -7),
                      ("2025-12-02", "CHI", "NYK", 1))
        rows.index = [10, 10, 3, 4]
        x, _ = build_situations(rows, None)
        self.assertTrue(rows.index.equals(x.index))
        self.assertGreater(x.adjusted_strength.iloc[0], 0)
        rows.loc[rows.Date >= "2025-12-02", "Win_Margin"] = 20
        changed, _ = build_situations(rows, None)
        pd.testing.assert_frame_equal(x.iloc[[0, 1, 3]], changed.iloc[[0, 1, 3]])
        self.assertNotEqual(x.adjusted_strength.iloc[2], changed.adjusted_strength.iloc[2])

    def test_no_travel_in_bubble(self):
        rows = sample(("2020-08-02", "LAL", "BOS", 1), ("2020-08-04", "DEN", "BOS", -1))
        x, groups = build_situations(rows, None)
        self.assertTrue((x[groups["Travel"]] == 0).all().all())

    def test_prior_box_overrides_archive_and_covers_games_without_prices(self):
        rows = sample(("2025-12-01", "LAL", "BOS", -20),
                      ("2025-12-02", "DEN", "BOS", 1),
                      ("2025-12-03", "NYK", "CHI", 1))
        with TemporaryDirectory() as root:
            path = Path(root) / "box.sqlite"
            con = sqlite3.connect(path)
            self.addCleanup(con.close)
            con.executescript("""
                CREATE TABLE player_game_finals(game_id, overtimes);
                CREATE TABLE player_game_logs(game_id, game_date, team_id, opponent_team_id, home_away,
                    source, pts, fgm, fga, fg3m, fta, tov, oreb, dreb);
            """)
            for gid, h, a, source in [(1, "LAL", "BOS", "nba"), (2, "CHI", "DAL", "nba"),
                                      (3, "NYK", "ATL", "other")]:
                con.execute("INSERT INTO player_game_finals VALUES (?, 1)", (gid,))
                for home, away, side, pts, made in [(h, a, "HOME", 120, 44), (a, h, "AWAY", 100, 34)]:
                    con.execute("""INSERT INTO player_game_logs VALUES
                        (?, '2025-12-01', ?, ?, ?, ?, ?, ?, 90, 12, 22, 13, 10, 32)""",
                        (gid, team_id(home), team_id(away), side, source, pts, made))
            con.commit()
            x, _ = build_situations(rows, path)
            self.assertTrue((x.iloc[0] == 0).all())
            self.assertEqual(x.ot_periods_3d[1], -1)
            self.assertEqual(x.games_3d[1], -1)
            self.assertGreater(x.match_shooting[1], 0)
            self.assertGreater(x.adjusted_strength[1], 0)
            self.assertEqual(x.games_3d[2], -1)
            self.assertLess(x.match_shooting[2], 0)
            con.execute("UPDATE player_game_logs SET fgm=10, pts=30 WHERE game_id=1 AND home_away='HOME'")
            con.commit()
            mutated, _ = build_situations(rows, path)
            pd.testing.assert_series_equal(x.iloc[0], mutated.iloc[0])
            self.assertLess(mutated.match_shooting[1], 0)
