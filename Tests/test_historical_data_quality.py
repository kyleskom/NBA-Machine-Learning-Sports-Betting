"""Stored-data gate: NBA_VALIDATE_STORED_DATA=1 python -m unittest Tests.test_historical_data_quality -v"""

import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from src.Utils.Data_Validation import audit_databases, read_table, sample_dates_by_year, selected_odds_tables, table_names
from Tests.test_data_validation import game_frame, team_frame

DATA_DIR = Path(__file__).resolve().parents[1] / "Data"


class TestHistoricalAudit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data_dir = Path(self.temp.name)
        teams = team_frame()
        teams.loc[0, "TEAM_NAME"] = "Boston Celtics"
        teams.loc[1, "TEAM_NAME"] = "New York Knicks"
        with sqlite3.connect(self.data_dir / "TeamData.sqlite") as con:
            for day in ["2025-01-01", "2025-01-02", "2025-06-01"]:
                teams.to_sql(day, con, index=False)
        self.odds = pd.concat([game_frame(False), game_frame(False)], ignore_index=True)
        self.odds.loc[1, "Date"] = "2025-06-01"
        self.dataset = pd.concat([game_frame(), game_frame()], ignore_index=True)
        self.dataset.loc[1, ["Date", "Date.1"]] = "2025-06-01"
        for pos in self.dataset.index:
            for idx, suffix in [(0, ""), (1, ".1")]:
                for field in ["GP", "W", "L", "W_PCT", "PTS"]:
                    self.dataset.loc[pos, field + suffix] = teams.loc[idx, field]
        self.write_games()

    def write_games(self):
        with sqlite3.connect(self.data_dir / "OddsData.sqlite") as con:
            self.odds.to_sql("2024-25", con, index=False, if_exists="replace")
        with sqlite3.connect(self.data_dir / "dataset.sqlite") as con:
            self.dataset.to_sql("dataset_fixture", con, index=False, if_exists="replace")

    def test_clean_cross_source_audit_is_read_only(self):
        def hashes():
            return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.data_dir.glob("*.sqlite")}
        before = hashes()
        report = audit_databases(self.data_dir)
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["game_rows_checked"], 4)
        self.assertEqual(report["coverage"]["odds"], {"2025": ["2025-01-02", "2025-06-01"]})
        self.assertEqual(hashes(), before)

    def test_cross_source_corruption_is_detected(self):
        self.dataset.loc[0, ["Score", "PTS", "Home-Team-Win"]] = [222, 111, 0]
        self.write_games()
        codes = {i["code"] for i in audit_databases(self.data_dir)["issues"]}
        self.assertTrue({"source_mismatch", "feature_mismatch", "incorrect_winner"}.issubset(codes))

    def test_postgame_feature_leakage_is_detected(self):
        with sqlite3.connect(self.data_dir / "TeamData.sqlite") as con:
            con.execute('UPDATE "2025-01-01" SET GP=9, W=5')
        issues = audit_databases(self.data_dir)["issues"]
        self.assertTrue(any(i["code"] == "postgame_features" and i["date"] == "2025-01-02" for i in issues))

    def test_pregame_features_are_checked_against_recorded_snapshot(self):
        self.dataset["SnapshotDate"] = ["2025-01-01", "2025-05-31"]
        self.write_games()
        with sqlite3.connect(self.data_dir / "TeamData.sqlite") as con:
            con.execute('CREATE TABLE "2025-05-31" AS SELECT * FROM "2025-06-01"')
            con.execute('UPDATE "2025-01-02" SET GP=11, W=7, W_PCT=0.636')
        self.assertFalse(audit_databases(self.data_dir)["issues"])
        self.dataset.loc[0, "GP"] = 11
        self.write_games()
        codes = {item["code"] for item in audit_databases(self.data_dir)["issues"]}
        self.assertIn("feature_mismatch", codes)

    def test_missing_and_ambiguous_sources_are_detected(self):
        self.odds = pd.concat([self.odds, self.odds.iloc[:1]], ignore_index=True)
        self.write_games()
        with sqlite3.connect(self.data_dir / "TeamData.sqlite") as con:
            con.execute('DROP TABLE "2025-06-01"')
        codes = {i["code"] for i in audit_databases(self.data_dir)["issues"]}
        self.assertTrue({"duplicate_game", "odds_match", "missing_snapshot"}.issubset(codes))

    def test_nonnumeric_sources_produce_findings_without_crashing(self):
        self.dataset["Score"] = "broken"
        self.odds["Win_Margin"] = None
        self.write_games()
        codes = {i["code"] for i in audit_databases(self.data_dir)["issues"]}
        self.assertTrue({"nonfinite_numeric", "source_mismatch", "incorrect_winner"}.issubset(codes))

    def test_missing_database_does_not_create_empty_file(self):
        path = self.data_dir / "OddsData.sqlite"
        path.unlink()
        with self.assertRaises(sqlite3.OperationalError):
            audit_databases(self.data_dir)
        self.assertFalse(path.exists())

    def test_schema_failures_are_reported_without_crashing(self):
        self.odds = self.odds.drop(columns="OU")
        self.dataset = self.dataset.drop(columns="Date")
        self.write_games()
        issues = audit_databases(self.data_dir)["issues"]
        self.assertEqual(sum(i["code"] == "missing_columns" for i in issues), 2)


class TestRepositoryDateCoverage(unittest.TestCase):
    def test_sample_covers_every_stored_year_with_multiple_dates(self):
        with sqlite3.connect((DATA_DIR / "OddsData.sqlite").as_uri() + "?mode=ro", uri=True) as con:
            frames = [read_table(con, t) for t in selected_odds_tables(table_names(con))]
        dates = pd.to_datetime(pd.concat(frames).Date, errors="raise")
        selected = sample_dates_by_year(dates, 4)
        self.assertEqual(set(selected), {str(y) for y in range(dates.dt.year.min(), dates.dt.year.max() + 1)})
        for year, values in selected.items():
            with self.subTest(year=year):
                available = dates[dates.dt.year.eq(int(year))].dt.strftime("%Y-%m-%d").nunique()
                self.assertEqual(len(values), min(4, available))
                self.assertGreaterEqual(len(values), 2)
                self.assertEqual(values, sorted(set(values)))

    @unittest.skipUnless(os.environ.get("NBA_VALIDATE_STORED_DATA") == "1",
                         "Set NBA_VALIDATE_STORED_DATA=1 for the strict stored-data gate; existing corruption currently fails it")
    def test_stored_data_is_clean(self):
        report = audit_databases(DATA_DIR)
        self.assertFalse(bool(report["issues"]),
                         f"Stored data failed validation: {report['issue_counts']}. "
                         "Run scripts/check_data_quality.py --report /tmp/nba-data-quality.json for row details.")


if __name__ == "__main__":
    unittest.main()
