"""Offline checks for repeated odds imports, legacy rest and NBA feed retries."""
from contextlib import closing
from importlib import import_module
import sqlite3
import unittest
from unittest.mock import patch

from src.Players import http

rest = import_module("src.Process-Data.Add_Days_Rest")
odds = import_module("src.Process-Data.Get_Odds_Data")


class TestCollection(unittest.TestCase):
    def test_unchanged_finals_do_not_rewrite_the_season(self):
        row = dict(Date="2025-10-30", Home="A", Away="B", Points=210, Win_Margin=10,
                   Days_Rest_Home=7, Days_Rest_Away=7)
        with closing(sqlite3.connect(":memory:")) as db:
            odds.merge_finals(db, "games", [row])
            writes = db.total_changes
            odds.merge_finals(db, "games", [row])
            self.assertEqual(db.total_changes, writes)

    def test_legacy_rest_carries_across_sides_and_skips_missing_dates(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE games(Date, Home, Away)")
            db.executemany("INSERT INTO games VALUES (?,?,?)", [
                ("2025-26-1231", "A", "B"), ("missing", "C", "A"), ("2025-26-0102", "C", "A")])
            rest.add_days_rest_to_dataset(db, "games")
            rows = db.execute("SELECT Days_Rest_Home, Days_Rest_Away FROM games ORDER BY rowid")
            self.assertEqual(rows.fetchall(), [(10, 10), (9, 9), (10, 2)])

    @patch("src.Players.http.time.sleep")
    @patch("src.Players.http.requests.get")
    def test_json_retries_and_binary_preserves_raw_bytes(self, get, sleep):
        response = get.return_value
        response.content, response.headers = b"{}", {"source": "fixture"}
        response.json.side_effect = [ValueError(), {}]
        self.assertEqual(http.get_json_with_metadata("test"), ({}, b"{}", response.headers))
        sleep.assert_called_once_with(1)
        self.assertEqual(http.get_bytes("test"), (b"{}", response.headers))
        self.assertEqual(response.json.call_count, 2)
