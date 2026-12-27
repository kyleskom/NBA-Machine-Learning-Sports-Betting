"""Offline tests for strictly earlier possession projections."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.forecast.possessions import build_possessions


class TestPossessions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "games.sqlite"
        self.con = sqlite3.connect(self.path)
        self.addCleanup(self.con.close)
        self.con.executescript("""
            CREATE TABLE player_game_finals(game_id, overtimes);
            CREATE TABLE player_game_logs(GAME_DATE, GAME_ID, TEAM_ID, OPPONENT_TEAM_ID, HOME_AWAY,
                                          SOURCE, PTS, FGA, FTA, OREB, TOV);
        """)
        self.rows = pd.DataFrame(dict(Date=["2025-12-02", "2025-12-01", "2025-12-03", "2025-12-02"],
                                     Home="DEN", Away="BOS", fair=.55, OU=224.), index=[1, 7, 3, 1])

    def game(self, gid, day, host, visitor, attempts=96, overtime=0, source="nba", final=True):
        if final:
            self.con.execute("INSERT INTO player_game_finals VALUES (?, ?)", (gid, overtime))
        for home, away, side, pts in [("DEN", "BOS", "HOME", host), ("BOS", "DEN", "AWAY", visitor)]:
            self.con.execute("""INSERT INTO player_game_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 10, 10)""",
                             (day, gid, team_id(home), team_id(away), side, source, pts, attempts))
        self.con.commit()

    def test_date_order_revisions_and_missing_history(self):
        self.game(1, "2025-12-01", 115, 94)
        self.game(2, "2025-12-02", 88, 105)
        x, groups = build_possessions(self.rows, self.path)
        self.assertTrue(x.index.equals(self.rows.index))
        self.assertTrue((x.iloc[1] == 0).all())
        self.assertGreater(x.poss_attack.iloc[0], 0)
        self.assertGreater(x.poss_defense.iloc[0], 0)
        self.assertEqual(list(x), sum(groups.values(), []))
        self.assertTrue(all(c.startswith("poss_") for c in x))
        self.assertTrue(np.isfinite(x.to_numpy()).all())
        self.con.execute("UPDATE player_game_logs SET PTS=128 WHERE GAME_ID=2 AND HOME_AWAY='HOME'")
        self.con.commit()
        changed, _ = build_possessions(self.rows, self.path)
        pd.testing.assert_frame_equal(changed.iloc[[0, 1, 3]], x.iloc[[0, 1, 3]])
        self.assertNotEqual(changed.poss_attack.iloc[2], x.poss_attack.iloc[2])
        prefix, _ = build_possessions(self.rows.iloc[:2], self.path)
        pd.testing.assert_frame_equal(prefix, x.iloc[:2])

    def test_unpriced_prior_finals_count_but_other_sources_do_not(self):
        # No price-history rows on these earlier dates.
        self.game(1, "2025-11-27", 120, 100, final=False)
        self.game(2, "2025-11-28", 80, 115, source="other")
        x, _ = build_possessions(self.rows, self.path)
        self.assertTrue((x == 0).all().all())
        self.game(3, "2025-11-29", 120, 100)
        x, _ = build_possessions(self.rows, self.path)
        self.assertTrue((x.poss_attack > 0).all())

    def test_live_receipt_limit_excludes_late_boxes(self):
        self.game(1, "2025-11-29", 120, 100)
        self.con.execute("ALTER TABLE player_game_logs ADD COLUMN FETCHED_AT TEXT")
        self.con.execute("UPDATE player_game_logs SET FETCHED_AT='2025-12-01T18:00:00.000000+00:00'")
        self.con.commit()
        before, _ = build_possessions(self.rows, self.path, matchup=True, observed="2025-12-01T17:59:59Z")
        after, _ = build_possessions(self.rows, self.path, matchup=True, observed="2025-12-01T18:00:00Z")
        self.assertTrue((before == 0).all().all())
        self.assertTrue((after.tempo > 0).all())

    def test_overtime_normalization(self):
        self.game(1, "2025-12-01", 144, 96)
        normal, _ = build_possessions(self.rows, self.path)
        # Identical points per possession and possessions per minute in 53 minutes.
        self.con.execute("UPDATE player_game_finals SET overtimes=1")
        self.con.execute("UPDATE player_game_logs SET FGA=106, PTS=CASE HOME_AWAY WHEN 'HOME' THEN 159 ELSE 106 END")
        self.con.commit()
        overtime, _ = build_possessions(self.rows, self.path)
        pd.testing.assert_frame_equal(overtime, normal)

    def test_markets_only_shift_contemporaneous_gaps(self):
        self.game(1, "2025-12-01", 115, 94)
        self.game(2, "2025-12-02", 88, 105)
        x, _ = build_possessions(self.rows, self.path)
        self.rows.loc[self.rows.Date == "2025-12-02", ["OU", "fair"]] = (226, .65)
        shifted, _ = build_possessions(self.rows, self.path)
        self.assertAlmostEqual(shifted.poss_total_gap_sum.iloc[0] - x.poss_total_gap_sum.iloc[0], -2.)
        self.assertLess(shifted.poss_margin_gap.iloc[0], x.poss_margin_gap.iloc[0])
        pd.testing.assert_series_equal(x.iloc[2], shifted.iloc[2])
        self.assertEqual(set(x.columns[(x != shifted).any()]), {
            "poss_margin_gap", "poss_fast_margin_gap", "poss_total_gap_sum", "poss_fast_total_gap_sum"})

    def test_invalid_paired_box_rejected(self):
        self.game(1, "2025-12-01", 115, 94)
        self.con.execute("DELETE FROM player_game_logs WHERE HOME_AWAY='AWAY'")
        self.con.commit()
        with self.assertRaisesRegex(ValueError, "Incomplete possession inputs"):
            build_possessions(self.rows, self.path)
