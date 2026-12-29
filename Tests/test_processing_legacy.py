import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path

from src.processing import fix_dates, rest
from src.Utils import Dictionaries as teams
from src.Utils import tools


class LegacyTeams(unittest.TestCase):
    def test_season_exports_and_aliases(self):
        self.assertEqual(teams.team_index_07["Seattle SuperSonics"], 26)
        self.assertEqual(teams.team_index_08["New Jersey Nets"], 17)
        self.assertEqual(teams.team_index_12["Brooklyn Nets"], 2)
        self.assertEqual(teams.team_index_12["Charlotte Bobcats"], 3)
        self.assertEqual(teams.team_index_12, teams.team_index_13)
        self.assertEqual(teams.team_index_12, teams.team_index_14)
        self.assertEqual(teams.team_index_current["Charlotte Hornets"], 3)
        for alias in ("Los Angeles Clippers", "LA Clippers"):
            self.assertEqual(teams.team_index_current[alias], 12)
        self.assertEqual(teams.canonical_team("New Orleans Hornets"), "New Orleans Pelicans")
        with self.assertRaises(ValueError):
            teams.team_positions(["Los Angeles Clippers", "LA Clippers"])


class LegacyRepairs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.database = Path(tmp.name) / "odds.sqlite"
        self.copy = Path(tmp.name) / "copy.sqlite"
        self.tables = ["odds_2019-20"]
        with closing(sqlite3.connect(self.database)) as con, con:
            con.execute('CREATE TABLE "odds_2019-20" ("index", Date, Home, Away)')
            con.executemany('INSERT INTO "odds_2019-20" VALUES (?, ?, ?, ?)', [
                (0, "2019-20-1231", "A", "B"),
                (1, "2019-20-0101", "B", "C"),
                (2, "2019-20-1002", "A", "B"),
            ])
            con.execute('CREATE TABLE incomplete (Home TEXT)')

    def test_interrupted_season_has_two_distinct_parsing_policies(self):
        value = "2019-20-1002"
        self.assertEqual(rest.get_date(value).date(), date(2019, 10, 2))
        self.assertEqual(tools.get_date(value), rest.get_date(value))
        self.assertEqual(fix_dates.parse_legacy_date(value, 2019, True), (date(2020, 10, 2), True))
        self.assertIsNone(rest.get_date("bad date"))
        self.assertIsNone(rest.get_date("2019-20-0231"))
        with self.assertRaises(AttributeError):
            tools.get_date("bad date")
        for days, expected in [(-1, 9), (0, 9), (1, 1), (8, 8), (12, 9)]:
            self.assertEqual(rest.clamp_days_rest(days), expected)
        self.assertEqual(rest.days_since_game("team", None, {}), 9)

    def test_original_file_untouched_and_repaired_copy_complete(self):
        source = self.database.read_bytes()
        rest.main(self.tables, self.database, self.copy)
        self.assertEqual(self.database.read_bytes(), source)
        fix_dates.main(self.tables, self.copy, in_place=True)
        with closing(sqlite3.connect(self.copy)) as con:
            rows = con.execute(
                'SELECT Date, Days_Rest_Home, Days_Rest_Away FROM "odds_2019-20_new"'
            ).fetchall()
        self.assertEqual(rows, [
            ("2019-12-31", 10, 10), ("2020-01-01", 1, 10), ("2020-10-02", 9, 9),
        ])
        with self.assertRaises(FileExistsError):
            rest.main(self.tables, self.database, self.copy)

    def test_preflight_checks_every_table_before_publication(self):
        source = self.database.read_bytes()
        with self.assertRaisesRegex(ValueError, "missing Date.*missing table"):
            fix_dates.main(self.tables + ["incomplete", "missing"], self.database, in_place=True)
        self.assertEqual(self.database.read_bytes(), source)
        with self.assertRaisesRegex(ValueError, "missing table"):
            rest.main(self.tables + ["missing"], self.database, self.copy)
        self.assertFalse(self.copy.exists())

    def test_timestamped_calendar_dates_are_never_rewritten_as_legacy_rest(self):
        with closing(sqlite3.connect(self.database)) as con, con:
            con.execute('CREATE TABLE modern (Date TEXT, Home TEXT, Away TEXT)')
            con.execute('INSERT INTO modern VALUES (?, ?, ?)', ("2025-10-01 00:00:00", "A", "B"))
        source = self.database.read_bytes()
        with self.assertRaisesRegex(ValueError, "calendar dates"):
            rest.main(["modern"], self.database, in_place=True)
        self.assertEqual(self.database.read_bytes(), source)
