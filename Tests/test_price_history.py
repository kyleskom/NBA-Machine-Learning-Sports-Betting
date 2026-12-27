import contextlib
from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.markets import connect, ingest, replay
from src.markets import history, price_archive
from src.markets.intelligence import close_benchmark
from src.markets.normalize import stamp
from src.Players.identity import team_id
from src.Utils.Expected_Value import no_vig


class PriceHistory(unittest.TestCase):
    day = date(2026, 12, 25)
    tip = datetime(2026, 12, 26, 1, tzinfo=timezone.utc)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = self.root / "board.sqlite"
        self.con = connect(self.db)
        self.addCleanup(self.con.close)

    def snapshot(self, minutes, **kwargs):
        fixture = dict(home_team="MIN", away_team="OKC", date=stamp(self.tip))
        game = dict(fixture, status="scheduled", home_ml=dict(a=-110, b=-120, c=-130),
                    away_ml=dict(a=100, b=105, c=110))
        when = self.tip - timedelta(minutes=minutes)
        ingest(self.con, self.day, [dict(game, **kwargs)], when, scheduled=[fixture])
        return replay(self.con, self.day, when)[0]["game_id"]

    def test_benchmark_requires_later_observed_prices_and_same_tip(self):
        gid = self.snapshot(30)
        cutoff = self.tip - timedelta(minutes=30)
        close = self.tip - timedelta(minutes=2)

        def grade(as_of, tip=self.tip, when=cutoff):
            return close_benchmark(self.con, self.day, gid, tip, when, as_of)

        self.snapshot(3, provider_time={"a": stamp(cutoff)})
        self.assertIsNone(grade(close))
        self.snapshot(2)
        self.assertIsNone(grade(close - timedelta(seconds=1)))
        self.assertIsNone(grade(close, when=close))
        self.assertIsNone(grade(self.tip, tip=self.tip + timedelta(minutes=1)))
        self.snapshot(1, status="started")
        result = grade(self.tip)
        self.assertEqual(result["close_books"], 3)
        self.assertEqual(result["reference_at"], stamp(close))
        self.assertEqual({q["received_at"] for q in result["quotes"]}, {stamp(close)})
        self.assertAlmostEqual(result["close_probability"], no_vig(-120, 105))

    def test_offline_cli_grades_clock_and_excludes_stale_prices(self):
        self.snapshot(30)
        self.snapshot(2, provider_time={"a": stamp(self.tip - timedelta(minutes=3))})
        output = self.root / "report.jsonl"
        args = ["--db", str(self.db), "--output", str(output), "--as-of", stamp(self.tip)]
        with contextlib.redirect_stdout(io.StringIO()) as result:
            history.main(args)
        summary = json.loads(result.getvalue())
        self.assertEqual(summary["games_with_clv"], 1)
        self.assertEqual(summary["provider_timed"], 1)
        self.assertEqual(summary["receipt_only"], 5)
        event = json.loads(output.read_text())
        self.assertEqual(len(event["offers"]), 3)
        self.assertEqual(len(event["closing_quotes"]), 3)
        with contextlib.redirect_stdout(io.StringIO()):
            history.main(args + ["--max-age-seconds", "59"])
        event = json.loads(output.read_text())
        self.assertEqual(len(event["closing_quotes"]), 2)
        self.assertTrue(all(q["clv_home"] is None for q in event["offers"]))

    def test_verified_postgame_archive_is_separate_and_replayable_offline(self):
        view = dict(gameId=1, gameStatusText="Final", startDate=stamp(self.tip),
                    homeTeam=dict(fullName="MIN"), awayTeam=dict(fullName="OKC"),
                    homeTeamScore=120, awayTeamScore=110)
        pair = dict(gameId=1, sportsbook="Book", openingLine=dict(homeOdds=-120, awayOdds=105),
                    currentLine=dict(homeOdds=-115, awayOdds=100))
        game = dict(gameView=view, oddsViews=[pair, dict(pair, sportsbook="Consensus")])
        data = dict(props=dict(pageProps=dict(oddsTables=[dict(oddsTableModel=dict(gameRows=[game]))])))
        raw = ('<script id="__NEXT_DATA__" type="application/json">' + json.dumps(data) + '</script>').encode()
        with patch.object(price_archive, "get_bytes", return_value=(raw, {})):
            board = price_archive.fetch(self.day)
        board["received_at"] = stamp(self.tip + timedelta(hours=3))
        (self.root / f"{self.day}.json").write_text(json.dumps(board))
        with self.con:
            self.con.executescript("""
                CREATE TABLE player_game_logs (GAME_DATE, GAME_ID, TEAM_ID, HOME_AWAY, PTS, SOURCE);
                CREATE TABLE player_game_finals (game_id);
                INSERT INTO player_game_finals VALUES ('nba');
            """)
            self.con.executemany("INSERT INTO player_game_logs VALUES (?, 'nba', ?, ?, ?, 'nba')",
                                 [(self.day.isoformat(), team_id("MIN"), "HOME", 120),
                                  (self.day.isoformat(), team_id("OKC"), "AWAY", 110)])
        with patch.object(price_archive, "fetch", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            price_archive.main(["--from-day", str(self.day), "--through", str(self.day),
                                "--cache", str(self.root), "--output", str(self.root),
                                "--players-db", str(self.db)])
        data = pd.read_csv(self.root / "prices-untimed.csv.gz")
        self.assertEqual(data.book.tolist(), ["book"])
        self.assertEqual(data.evidence.tolist(), ["untimed_postgame"])
        self.assertEqual(data.open_home.tolist(), [-120])
        self.assertEqual(data.latest_home.tolist(), [-115])
        self.assertEqual(replay(self.con, self.day, self.tip), [])
        board["rows"][0]["gameView"]["homeTeamScore"] = 119
        finals = price_archive.nba_finals(self.db, self.day, self.day)
        self.assertEqual(list(price_archive.verified(board, finals)), [])
