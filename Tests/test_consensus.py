"""Retrospective benchmark imports cannot become observed sportsbook quotes."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.markets.consensus import verified


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "data.sqlite"
        with sqlite3.connect(self.db) as con:
            con.executescript("""
                CREATE TABLE player_game_logs(game_id, game_date, team_id, home_away, pts, season, source);
                CREATE TABLE player_game_finals(game_id);
                INSERT INTO player_game_finals VALUES (1);
                INSERT INTO player_game_logs VALUES
                (1, '2026-10-20', 1610612738, 'HOME', 100, '2026-27', 'nba'),
                (1, '2026-10-20', 1610612742, 'AWAY', 101, '2026-27', 'nba');
            """)
        self.frame = pd.DataFrame([dict(
            season="2026-27", season_type="regular", date_et="2026-10-20",
            home_team="BOS", away_team="DAL", home_score=100, away_score=101,
            open_home_win_prob=.51, close_home_win_prob=.52, close_fair_home_odds=1.92,
            open_spread_home=-1, close_spread_home=-1.5, open_total=210, close_total=212)])

    def test_exact_finals_only_and_no_price_inference(self):
        result = verified(self.frame, self.db, self.db)
        self.assertEqual(result.archived_prices.tolist(), [False])
        self.assertFalse({"close_fair_home_odds", "ML_Home", "ML_Away", "cutoff"} & set(result))
        self.assertTrue(verified(self.frame.assign(home_score=99), self.db, self.db).empty)
        with sqlite3.connect(self.db) as con:
            con.executescript("""
                CREATE TABLE "odds_2026-27"(Date,Home,Away,ML_Home,ML_Away);
                INSERT INTO "odds_2026-27" VALUES ('2026-10-20','BOS','DAL',-125,105);
            """)
        self.assertEqual(verified(self.frame, self.db, self.db).archived_prices.tolist(), [True])

    def test_invalid_or_ambiguous_source(self):
        for invalid in (self.frame.assign(season="2025-26"), self.frame.assign(close_home_win_prob=1.1),
                        pd.concat([self.frame, self.frame.assign(home_team="Boston Celtics")])):
            with self.assertRaises(ValueError):
                verified(invalid, self.db, self.db)
