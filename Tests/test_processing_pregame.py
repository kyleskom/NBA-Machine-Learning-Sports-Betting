import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import pandas as pd

from src.processing import games
from src.processing.reconcile import season_odds


def matchup(home="Atlanta Hawks", away="Boston Celtics", **updates):
    row = {
        "Date": "2025-10-22", "Home": home, "Away": away, "OU": 210,
        "Points": 210, "Win_Margin": 4, "Days_Rest_Home": 1, "Days_Rest_Away": 2,
    }
    return {**row, **updates}


def snapshot(day, offset=0):
    names = ["Atlanta Hawks", "Boston Celtics", "LA Clippers", "Charlotte Hornets"]
    return pd.DataFrame({
        "index": range(30), "TEAM_ID": range(30), "TEAM_NAME": names + [f"Team{i}" for i in range(26)],
        "PTS": range(offset, offset + 30), "Date": day,
    })


class PregameTests(unittest.TestCase):
    def test_game_reconciliation_keeps_legacy_and_reports_ambiguous_rows(self):
        preferred = [
            matchup(), matchup("LA Clippers", "Charlotte Bobcats"), matchup("A", "B", Win_Margin=0),
        ]
        alternate = [
            matchup(OU=212), matchup("Los Angeles Clippers", "Charlotte Hornets"), matchup("C", "D"),
        ]
        report = []
        with closing(sqlite3.connect(":memory:")) as con:
            pd.DataFrame(preferred).to_sql("odds_2025-26_new", con, index=False)
            pd.DataFrame(alternate).to_sql("2025-26", con, index=False)
            legacy = season_odds(con, "2025-26", report=report)
            pregame = season_odds(con, "2025-26", pregame=True)
        self.assertEqual(legacy.to_dict("records"), preferred)
        self.assertEqual(list(pregame.Home), ["LA Clippers", "C"])
        self.assertEqual([r["pregame_odds"] for r in report], [
            "conflict", "preferred", "invalid", "supplement",
        ])
        self.assertEqual(report[0]["differences"], "OU")

    def test_snapshot_identity_and_date_validation(self):
        with closing(sqlite3.connect(":memory:")) as con:
            frame = snapshot("2025-10-22")
            frame.to_sql("2025-10-21", con, index=False)
            with self.assertRaisesRegex(ValueError, "dates disagree"):
                games.snapshot_teams(con, "2025-10-21", {}, True)
            frame.loc[1, "TEAM_ID"] = 0
            frame.to_sql("2025-10-22", con, index=False)
            with self.assertRaisesRegex(ValueError, "team ID"):
                games.snapshot_teams(con, "2025-10-22", {}, True)

    def test_legacy_and_pregame_tables_coexist(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "config.toml"
            config.write_text('[create-games.2025-26]\nstart_date="2025-10-21"\nend_date="2026-6-30"\n')
            opts = dict(config=config, teams_db=root / "stats.db",
                        odds_db=root / "odds.db", output=root / "out.db")
            with closing(sqlite3.connect(opts["teams_db"])) as con:
                snapshot("2025-06-01").to_sql("2025-06-01", con, index=False)
                snapshot("2025-10-21").iloc[::-1].to_sql("2025-10-21", con, index=False)
                snapshot("2025-10-22", 100).to_sql("2025-10-22", con, index=False)
            with closing(sqlite3.connect(opts["odds_db"])) as con:
                pd.DataFrame([
                    matchup(Date="2025-10-21"), matchup(),
                    matchup("Los Angeles Clippers", "Charlotte Hornets", Points=212, Win_Margin=-4),
                ]).to_sql("2025-26", con, index=False)

            with mock.patch.object(games, "fetch_team_table", wraps=games.fetch_team_table) as fetch:
                games.main(**opts)
                self.assertEqual(fetch.call_count, 2)
            games.main(**opts, pregame=True, odds_report=root / "report.csv")
            with closing(sqlite3.connect(opts["output"])) as con:
                legacy = pd.read_sql_query('SELECT * FROM "dataset_2012-26"', con)
                pregame = pd.read_sql_query('SELECT * FROM "dataset_pregame_v1"', con)

            self.assertEqual(len(pd.read_csv(root / "report.csv")), 3)
            self.assertIn("index.1", legacy)
            self.assertNotIn("SnapshotDate", legacy)
            self.assertEqual(list(legacy.PTS), [29, 100, 112])
            self.assertNotIn("index.1", pregame)
            self.assertEqual(list(pregame.PTS), [0, 2])
            self.assertEqual(list(pregame["PTS.1"]), [1, 3])
            self.assertEqual(list(pregame["OU-Cover"]), [2, 1])
            self.assertEqual(list(pregame["Home-Team-Win"]), [1, 0])
            self.assertTrue((pregame.SnapshotDate < pregame.Date).all())
            self.assertTrue((pregame.Date == pregame["Date.1"]).all())

    def test_quarantine_extreme_totals_and_ambiguous_team_days_only_for_pregame(self):
        rows = [
            matchup("Phoenix Suns", "New York Knicks", Points=22, Win_Margin=2),
            matchup("Minnesota Timberwolves", "Los Angeles Clippers"),
            matchup("LA Clippers", "Portland Trail Blazers"),
            matchup("A", "B", Points=402),
            matchup("C", "D", Points=134),
        ]
        report = []
        with closing(sqlite3.connect(":memory:")) as con:
            pd.DataFrame(rows).to_sql("2025-26", con, index=False)
            self.assertEqual(season_odds(con, "2025-26").to_dict("records"), rows)
            reviewed = season_odds(con, "2025-26", pregame=True, report=report)
        self.assertEqual(list(reviewed.Home), ["C"])
        self.assertEqual([entry["pregame_odds"] for entry in report], [
            "suspect_total", "ambiguous_team_day", "ambiguous_team_day", "suspect_total", "preferred",
        ])
