import importlib
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

create_games = importlib.import_module("src.Process-Data.Create_Games")


def snapshot(day, stats=(21, 11)):
    return pd.DataFrame({
        "TEAM_NAME": ["LA Clippers", "Atlanta Hawks"],
        "TEAM_ID": [2, 1],
        "Date": [day, day],
        "STAT_A": list(stats),
    })


class TestCreateGames(unittest.TestCase):

    def test_normalize_date(self):
        self.assertEqual(create_games.normalize_date("2025-01-02"), "2025-01-02")
        self.assertEqual(create_games.normalize_date(datetime(2025, 1, 2, 12)), "2025-01-02")

    def test_prior_snapshot_excludes_today_previous_season_and_stale_data(self):
        dates = ["2024-10-20", "2024-10-23"]
        self.assertIsNone(create_games.prior_snapshot(dates, "2024-10-23", "2024-10-23"))
        self.assertIsNone(create_games.prior_snapshot(dates, "2024-11-01", "2024-10-23"))
        self.assertEqual(create_games.prior_snapshot(dates, "2024-10-24", "2024-10-23"), "2024-10-23")

    def test_select_odds_table(self):
        with sqlite3.connect(":memory:") as con:
            con.execute('CREATE TABLE "odds_2024-25_new" (Date TEXT)')
            con.execute('CREATE TABLE "2023-24" (Date TEXT)')
            self.assertEqual(create_games.select_odds_table(con, "2024-25"), "odds_2024-25_new")
            self.assertEqual(create_games.select_odds_table(con, "2023-24"), "2023-24")
            self.assertIsNone(create_games.select_odds_table(con, "2022-23"))

    def test_named_teams_and_ambiguous_aliases(self):
        day = "2025-01-01"
        with sqlite3.connect(":memory:") as con:
            frame = snapshot(day)
            frame.to_sql(day, con, index=False)
            teams = create_games.fetch_team_table(con, day)
            self.assertIsNone(create_games.build_game_features(teams, "Boston Celtics", "LA Clippers"))
            self.assertIsNone(create_games.build_game_features(teams, "Los Angeles Clippers", "LA Clippers"))
            frame.loc[1, "TEAM_NAME"] = "Los Angeles Clippers"
            frame.to_sql(day, con, if_exists="replace", index=False)
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                create_games.fetch_team_table(con, day)

    def test_mislabeled_snapshot_rejected(self):
        with sqlite3.connect(":memory:") as con:
            snapshot("2025-01-02").to_sql("2025-01-01", con, index=False)
            with self.assertRaisesRegex(ValueError, "dates disagree"):
                create_games.fetch_team_table(con, "2025-01-01")

    def test_main_writes_pregame_dataset_preserves_game_dates_and_labels(self):
        config = {"create-games": {"2024-25": {"start_date": "2024-10-22", "end_date": "2025-06-22"}}}
        row = {
            "Date": "2025-01-02 16:00:00", "Home": "Atlanta Hawks", "Away": "Los Angeles Clippers",
            "OU": 205, "Points": 205, "Win_Margin": 5, "Days_Rest_Home": 2, "Days_Rest_Away": 4,
        }
        odds = pd.DataFrame([row, dict(row, Date="2025-01-03", Points=0, Win_Margin=0)])
        with tempfile.TemporaryDirectory() as tmpdir:
            odds_path = Path(tmpdir) / "odds.sqlite"
            teams_path = Path(tmpdir) / "teams.sqlite"
            out_path = Path(tmpdir) / "out.sqlite"
            with sqlite3.connect(odds_path) as con:
                odds.to_sql("2024-25", con, index=False)
            with sqlite3.connect(teams_path) as con:
                snapshot("2025-01-01").to_sql("2025-01-01", con, index=False)
                snapshot("2025-01-02", (999, 888)).to_sql("2025-01-02", con, index=False)
            with patch.object(create_games.toml, "load", return_value=config), patch.multiple(
                create_games, ODDS_DB_PATH=odds_path, TEAMS_DB_PATH=teams_path, OUTPUT_DB_PATH=out_path,
            ):
                create_games.main()
                create_games.main()
            with sqlite3.connect(out_path) as con:
                df = pd.read_sql_query("SELECT * FROM dataset_pregame", con)
        self.assertEqual(len(df), 1)
        self.assertEqual(list(df.loc[0, ["Date", "Date.1", "SnapshotDate"]]),
                         ["2025-01-02", "2025-01-02", "2025-01-01"])
        self.assertEqual(list(df.loc[0, ["STAT_A", "STAT_A.1"]]), [11, 21])
        self.assertEqual(list(df.loc[0, ["Score", "Home-Team-Win", "OU-Cover"]]), [205, 1, 2])
