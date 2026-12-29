import sqlite3
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import pandas as pd

from src.processing import odds as get_odds_data


class DummyScoreboard:
    def __init__(self, games):
        self.games = games


def build_game():
    return {
        "home_team": "Team A",
        "away_team": "Team B",
        "total": {"fanduel": 210.5},
        "away_spread": {"fanduel": -3.5},
        "home_ml": {"fanduel": -150},
        "away_ml": {"fanduel": 130},
        "away_score": 100,
        "home_score": 110,
    }


def build_row(date_value):
    return {
        "Date": date_value,
        "Home": "Team A",
        "Away": "Team B",
        "OU": 210.5,
        "Spread": -3.5,
        "ML_Home": -150,
        "ML_Away": 130,
        "Points": 210,
        "Win_Margin": 10,
        "Days_Rest_Home": 2,
        "Days_Rest_Away": 7,
    }


class TestGetOddsData(unittest.TestCase):

    def test_iter_dates_inclusive(self):
        dates = list(get_odds_data.iter_dates(date(2025, 1, 1), date(2025, 1, 3)))
        self.assertEqual(dates, [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)])

    def test_parse_date_value(self):
        self.assertEqual(get_odds_data.parse_date_value("2025-01-02"), date(2025, 1, 2))
        self.assertEqual(get_odds_data.parse_date_value("2025-01-03 00:00:00"), date(2025, 1, 3))
        self.assertEqual(get_odds_data.parse_date_value(datetime(2025, 1, 4, 5, 6, 7)), date(2025, 1, 4))
        self.assertIsNone(get_odds_data.parse_date_value("not-a-date"))

    def test_select_current_season(self):
        config = {
            "get-odds-data": {
                "2025-26": {
                    "start_date": "2025-10-01",
                    "end_date": "2026-06-01",
                    "start_year": "2025",
                    "end_year": "2026",
                }
            }
        }
        season_key, value, start_date, end_date = get_odds_data.select_current_season(
            config, date(2025, 12, 1)
        )
        self.assertEqual(season_key, "2025-26")
        self.assertEqual(value["start_year"], "2025")
        self.assertEqual(start_date, date(2025, 10, 1))
        self.assertEqual(end_date, date(2026, 6, 1))

    def test_get_existing_dates(self):
        with sqlite3.connect(":memory:") as con:
            con.execute('CREATE TABLE "2025-26" (Date TEXT)')
            con.execute('INSERT INTO "2025-26" (Date) VALUES (?)', ("2025-10-01",))
            con.execute('INSERT INTO "2025-26" (Date) VALUES (?)', ("2025-10-02 00:00:00",))
            dates = get_odds_data.get_existing_dates(con, "2025-26")
        self.assertEqual(dates, {date(2025, 10, 1), date(2025, 10, 2)})

    def test_get_teams_last_played(self):
        with sqlite3.connect(":memory:") as con:
            con.execute('CREATE TABLE "2025-26" (Date TEXT, Home TEXT, Away TEXT)')
            con.execute(
                'INSERT INTO "2025-26" (Date, Home, Away) VALUES (?, ?, ?)',
                ("2025-10-01", "Team A", "Team B"),
            )
            con.execute(
                'INSERT INTO "2025-26" (Date, Home, Away) VALUES (?, ?, ?)',
                ("2025-10-03", "Team A", "Team C"),
            )
            con.execute(
                'INSERT INTO "2025-26" (Date, Home, Away) VALUES (?, ?, ?)',
                ("2025-10-02", "Team B", "Team C"),
            )
            teams_last_played = get_odds_data.get_teams_last_played(con, "2025-26", date(2025, 10, 4))
        self.assertEqual(teams_last_played["Team A"], date(2025, 10, 3))
        self.assertEqual(teams_last_played["Team B"], date(2025, 10, 2))
        self.assertEqual(teams_last_played["Team C"], date(2025, 10, 3))

    def test_append_game_rows_updates_days_rest(self):
        game_rows = []
        teams_last_played = {"Team A": date(2025, 1, 1)}
        get_odds_data.append_game_rows(
            game_rows,
            date(2025, 1, 3),
            build_game(),
            "fanduel",
            teams_last_played,
        )
        self.assertEqual(len(game_rows), 1)
        self.assertEqual(game_rows[0]["Days_Rest_Home"], 2)
        self.assertEqual(game_rows[0]["Days_Rest_Away"], 7)
        self.assertEqual(teams_last_played["Team A"], date(2025, 1, 3))
        self.assertEqual(teams_last_played["Team B"], date(2025, 1, 3))

    def test_collect_odds_for_dates(self):
        with mock.patch.object(get_odds_data, "fetch_scoreboard", return_value=DummyScoreboard([build_game()])), \
             mock.patch.object(get_odds_data.time, "sleep"):
            rows = get_odds_data.collect_odds_for_dates(
                [date(2025, 1, 1)],
                "fanduel",
                {},
            )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Home"], "Team A")

    def test_backfill_season_appends_missing_dates(self):
        config_value = {
            "start_date": "2025-10-01",
            "end_date": "2025-10-02",
            "start_year": "2025",
            "end_year": "2026",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "odds.sqlite"
            with sqlite3.connect(db_path) as con:
                pd.DataFrame([build_row("2025-10-01")]).to_sql(
                    "2025-26", con, if_exists="replace", index=False
                )
                with mock.patch.object(
                    get_odds_data,
                    "fetch_scoreboard",
                    side_effect=lambda d: DummyScoreboard([build_game()]) if d == date(2025, 10, 2) else None,
                ), mock.patch.object(get_odds_data.time, "sleep"):
                    get_odds_data.backfill_season(
                        con,
                        "2025-26",
                        config_value,
                        "fanduel",
                        date(2025, 10, 3),
                    )
                df = pd.read_sql_query('SELECT * FROM "2025-26"', con)
        self.assertEqual(len(df.index), 2)
        self.assertEqual(df.iloc[1]["Days_Rest_Home"], 1)

    def test_optional_partial_date_backfill_only_adds_absent_matchups(self):
        existing = {date(2025, 10, 1): [("Team A", "Team B")]}
        other = dict(build_game(), home_team="Team C", away_team="Team D")
        scoreboard = DummyScoreboard([build_game(), other, other])
        with mock.patch.object(get_odds_data, "fetch_scoreboard", return_value=scoreboard) as fetch, \
             mock.patch.object(get_odds_data.time, "sleep") as sleep:
            self.assertEqual(get_odds_data.collect_odds_for_dates(existing, "fanduel", {}, existing), [])
            fetch.assert_not_called()
            result = get_odds_data.collect_odds_for_dates(
                existing, "fanduel", {}, existing, include_partial=True
            )
        self.assertEqual([row["Home"] for row in result], ["Team C"])
        sleep.assert_called_once()

    def test_missing_price_and_empty_responses_do_not_advance_rest(self):
        incomplete = [
            dict(build_game(), total={}), dict(build_game(), home_ml={"fanduel": None}),
            dict(build_game(), away_score=None),
        ]
        boards = [None, DummyScoreboard(incomplete), DummyScoreboard([build_game()])]
        days = [date(2025, 1, day) for day in (10, 11, 12)]
        with mock.patch.object(get_odds_data, "fetch_scoreboard", side_effect=boards), \
             mock.patch.object(get_odds_data.time, "sleep") as sleep:
            rows = get_odds_data.collect_odds_for_dates(days, "fanduel", {"Team A": date(2025, 1, 1)})
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["Days_Rest_Home"], rows[0]["Days_Rest_Away"]), (11, 7))

    def test_odds_update_through_today_then_backfill_yesterday_only(self):
        config = {"get-odds-data": {
            "2025-26": {"start_date": "2025-10-01", "end_date": "2025-10-04"}
        }}
        with tempfile.TemporaryDirectory() as tmpdir, \
             mock.patch.object(get_odds_data, "fetch_scoreboard", return_value=DummyScoreboard([])) as fetch, \
             mock.patch.object(get_odds_data.time, "sleep"):
            path = Path(tmpdir) / "odds.sqlite"
            with sqlite3.connect(path) as con:
                pd.DataFrame([build_row("2025-10-02")]).to_sql("2025-26", con, index=False)
            options = dict(config=config, db_path=path, today=date(2025, 10, 3))
            get_odds_data.main(**options)
            get_odds_data.main(**options, backfill=True)
            self.assertEqual(fetch.call_args_list, [
                mock.call(date(2025, 10, 3)), mock.call(date(2025, 10, 1)),
            ])

    def test_nonfinal_status_never_supplies_a_score_or_updates_rest(self):
        rows, last_played = [], {}
        day = date(2025, 1, 1)
        for status in ("Q2 00:36", "2nd 00:36", "in-progress", "scheduled", "13:00 ET", "postponed"):
            live = dict(build_game(), status=status, home_score=56, away_score=44)
            self.assertFalse(get_odds_data.append_game_rows(rows, day, live, "fanduel", last_played))
        self.assertEqual((rows, last_played), ([], {}))
        for status in ("Final", "FINAL/OT", "final - 2OT", "completed", "finished", "", None):
            final = dict(build_game(), status=status)
            self.assertTrue(get_odds_data.append_game_rows([], day, final, "fanduel", {}))

    def test_clippers_aliases_share_rest_across_feed_and_database_rows(self):
        start, end = date(2025, 1, 1), date(2025, 1, 2)
        first = dict(build_game(), home_team="Los Angeles Clippers")
        second = dict(build_game(), home_team="Team C", away_team="LA Clippers")
        rows, last_played = [], {}
        get_odds_data.append_game_rows(rows, start, first, "fanduel", last_played)
        get_odds_data.append_game_rows(rows, end, second, "fanduel", last_played)
        self.assertEqual(rows[0]["Home"], "Los Angeles Clippers")
        self.assertEqual(rows[1]["Days_Rest_Away"], 1)
        with sqlite3.connect(":memory:") as con:
            get_odds_data.append_season(con, "2024-25", rows[:1])
            stored = get_odds_data.get_teams_last_played(con, "2024-25", end)
            self.assertEqual(stored["LA Clippers"], start)
            existing = get_odds_data.get_existing_games_by_date(con, "2024-25", start, end)
            with mock.patch.object(get_odds_data, "fetch_scoreboard", return_value=DummyScoreboard([second])), \
                 mock.patch.object(get_odds_data.time, "sleep"):
                replay = get_odds_data.collect_odds_for_dates([start, end], "fanduel", {}, existing)
            self.assertEqual(replay[0]["Days_Rest_Away"], 1)
