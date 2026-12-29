import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import pandas as pd
import toml

from src.processing import games as create_games


class TestCreateGames(unittest.TestCase):

    def test_normalize_date(self):
        self.assertEqual(create_games.normalize_date("2025-01-02"), "2025-01-02")
        self.assertEqual(create_games.normalize_date(datetime(2025, 1, 2, 12, 0, 0)), "2025-01-02")

    def test_get_team_index_map(self):
        self.assertIs(create_games.get_team_index_map("2023-24"), create_games.team_index_current)
        self.assertIs(create_games.get_team_index_map("2015-16"), create_games.team_index_14)
        self.assertIs(create_games.get_team_index_map("bad-key"), create_games.team_index_current)

    def test_select_odds_table(self):
        with sqlite3.connect(":memory:") as con:
            con.execute('CREATE TABLE "odds_2024-25_new" (Date TEXT)')
            con.execute('CREATE TABLE "2023-24" (Date TEXT)')
            self.assertEqual(create_games.select_odds_table(con, "2024-25"), "odds_2024-25_new")
            self.assertEqual(create_games.select_odds_table(con, "2023-24"), "2023-24")
            self.assertIsNone(create_games.select_odds_table(con, "2022-23"))

    def test_build_game_features(self):
        team_df = pd.DataFrame(
            {
                "TEAM_ID": list(range(30)),
                "TEAM_NAME": [f"Team {i}" for i in range(30)],
                "STAT_A": list(range(30)),
            }
        )
        index_map = {"Team A": 0, "Team B": 1}
        features = create_games.build_game_features(team_df, "Team A", "Team B", index_map)
        self.assertIsNotNone(features)
        self.assertIn("TEAM_NAME", features.index)
        self.assertIn("TEAM_NAME.1", features.index)

    def test_fetch_team_table_missing(self):
        with sqlite3.connect(":memory:") as con:
            result = create_games.fetch_team_table(con, "2025-01-02")
        self.assertIsNone(result)

    def test_main_writes_dataset(self):
        config = {
            "create-games": {
                "2023-24": {
                    "start_date": "2023-10-23",
                    "end_date": "2024-04-28",
                }
            }
        }
        odds_rows = [
            {
                "Date": "2025-01-02",
                "Home": "Atlanta Hawks",
                "Away": "Boston Celtics",
                "OU": 210.5,
                "Points": 205.0,
                "Win_Margin": 5,
                "Days_Rest_Home": 2,
                "Days_Rest_Away": 4,
            }
        ]
        team_df = pd.DataFrame(
            {
                "TEAM_ID": list(range(30)),
                "TEAM_NAME": [f"Team {i}" for i in range(30)],
                "STAT_A": list(range(30)),
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            odds_path = Path(tmpdir) / "odds.sqlite"
            teams_path = Path(tmpdir) / "teams.sqlite"
            out_path = Path(tmpdir) / "out.sqlite"

            with sqlite3.connect(odds_path) as con:
                pd.DataFrame(odds_rows).to_sql("2023-24", con, if_exists="replace", index=False)
            with sqlite3.connect(teams_path) as con:
                team_df.to_sql("2025-01-02", con, if_exists="replace", index=False)

            config_path = Path(tmpdir) / "config.toml"
            with config_path.open("w") as file:
                toml.dump(config, file)
            create_games.main(config=config_path, odds_db=odds_path, teams_db=teams_path, output=out_path)

            with sqlite3.connect(out_path) as con:
                df = pd.read_sql_query('SELECT * FROM "dataset_2012-26"', con)

        self.assertEqual(len(df.index), 1)
        self.assertIn("Score", df.columns)
        self.assertIn("OU-Cover", df.columns)
        self.assertEqual(list(df.iloc[0, -6:]), [205.0, 1.0, 210.5, 0.0, 2.0, 4.0])
