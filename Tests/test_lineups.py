"""Offline checks for NBA rotation and play-by-play ingestion and projection."""
from datetime import date
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from requests import HTTPError, Response

from scripts import backfill_lineups as download
from src.Players.http import FeedError
from src.Players.identity import team_id
from src.forecast import lineups


HOME, AWAY = map(team_id, ["ATL", "BOS"])
DAY = date(2024, 1, 1)


def source(gid):
    rotations = dict(parameters={"GameID": gid}, resultSets=[])
    for team, start in ((HOME, 10), (AWAY, 20)):
        rows = [[gid, team, i, 0, 28800] for i in range(start, start + 5)]
        if team == HOME:
            rows[0][-1] = 600
            rows.append([gid, HOME, 15, 600, 28800])
        rotations["resultSets"].append(dict(
            headers=["GAME_ID", "TEAM_ID", "PERSON_ID", "IN_TIME_REAL", "OUT_TIME_REAL"],
            rowSet=rows))

    def action(team, kind, clock, home, away):
        return dict(teamId=team, clock=clock, actionType=kind, period=1, scoreHome=home, scoreAway=away)

    play = dict(game=dict(gameId=gid, actions=[
        action(HOME, "Made Shot", "PT11M00.00S", "2", "0"),
        action(HOME, "Substitution", "PT11M00.00S", "", ""),
        action(AWAY, "Missed Shot", "PT11M00.00S", "", ""),
        action(AWAY, "Made Shot", "PT10M45.00S", "2", "2"),
        action(HOME, "Made Shot", "PT10M33.00S", "5", "2"),
        dict(action(0, "period", "PT00M00.00S", "5", "2"), period=4, subType="end"),
    ]))
    return rotations, play


def fetch(url, params, **kwargs):
    rotation, play = source(params["GameID"])
    doc = rotation if url.endswith("gamerotation") else play
    return doc, json.dumps(doc).encode(), {}


class LineupTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "nba.sqlite"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE player_game_logs (
                GAME_DATE, GAME_ID, SEASON, TEAM_ID, HOME_AWAY, PLAYER_ID, MIN, PTS, SOURCE,
                FETCHED_AT, FGA DEFAULT 0, FTA DEFAULT 0, AST DEFAULT 0);
            CREATE TABLE player_game_finals (game_id TEXT PRIMARY KEY, overtimes, fingerprint);
        """)
        for n in range(1, 5):
            gid = f"nba:{n}"
            self.db.execute("INSERT INTO player_game_finals VALUES (?,0,'verified')", (gid,))
            for i in [*range(10, 16), *range(20, 25)]:
                home = i < 20
                self.db.execute("""INSERT INTO player_game_logs
                    (GAME_DATE,GAME_ID,SEASON,TEAM_ID,HOME_AWAY,PLAYER_ID,MIN,PTS,SOURCE,FETCHED_AT)
                    VALUES(?,?,'2023-24',?,?,?,?,?,'nba','2024-01-05')""",
                    (f"2024-01-0{n}", gid, HOME if home else AWAY, "HOME" if home else "AWAY",
                     f"nba:{i}", {10: 1, 15: 47}.get(i, 48), {10: 2, 15: 3, 20: 2}.get(i, 0)))
        self.db.commit()

    @patch.object(download.time, "sleep")
    @patch.object(download, "get_json_with_metadata", side_effect=fetch)
    def test_stride_cache_switch_boundary_and_invalid_minute_evidence(self, http, sleep):
        def collect():
            return list(download.backfill(self.db, DAY, date(2024, 1, 4), stride=2))
        self.assertEqual([r["game_id"] for r in collect()], ["nba:1", "nba:3"])
        self.assertEqual(collect(), [])
        self.assertEqual(http.call_count, 4)
        games = list(lineups.archive(self.db, date(2024, 1, 3)))
        self.assertEqual(len(games), 1)
        _, _, events = games[0]
        self.assertEqual([e[3] for e in events], [2, 2, 3])
        self.assertIn("nba:10", events[0][1])
        self.assertIn("nba:15", events[1][2])
        self.db.execute("UPDATE player_game_logs SET MIN=5 WHERE PLAYER_ID='nba:10'")
        errors = {}
        self.assertFalse(list(lineups.archive(self.db, date.max, errors=errors)))
        self.assertEqual(len(errors), 2)

    @patch.object(download.time, "sleep")
    @patch.object(download, "get_json_with_metadata", side_effect=fetch)
    def test_uses_only_earlier_rotations_and_observed_receipts(self, http, sleep):
        rows = pd.DataFrame(dict(Date=["2024-01-08", "2024-01-04"], Home="ATL", Away="BOS"))
        self.assertFalse(lineups.build_lineups(rows, self.path).to_numpy().any())
        list(download.backfill(self.db, DAY, date(2024, 1, 4)))
        self.db.execute("UPDATE nba_lineup_sources SET fetched_at='2024-01-07T11:00:00.000000+00:00'")
        self.db.commit()
        early = lineups.build_lineups(rows, self.path, observed="2024-01-07T10:59:59Z")
        self.assertFalse(early.to_numpy().any())
        x = lineups.build_lineups(rows, self.path, observed="2024-01-07T11:00:00Z")
        self.assertEqual(x.lineup_covered.tolist(), [1., 0.])
        self.assertGreater(x.lineup_offense[0], 0)
        flipped = lineups.build_lineups(rows.assign(Home="BOS", Away="ATL"), self.path)
        np.testing.assert_allclose(x[lineups.LINEUP_DIFF], -flipped[lineups.LINEUP_DIFF])
        np.testing.assert_allclose(x[lineups.LINEUP_SUM], flipped[lineups.LINEUP_SUM])

    @patch.object(download.time, "sleep")
    def test_retries_rate_limited_source_and_stops_without_partial_pairs(self, sleep):
        response = Response()
        response.status_code = 429
        response.headers["Retry-After"] = "90"
        error = FeedError("Too many requests")
        error.__cause__ = HTTPError(response=response)
        with patch.object(download, "get_json_with_metadata", side_effect=error) as http:
            results = list(download.backfill(self.db, DAY, date(2024, 1, 4)))
        self.assertEqual([x.args[0] for x in sleep.call_args_list], [90, 90])
        self.assertTrue(results[0]["stopped"])
        self.assertEqual(http.call_count, 3)
        self.assertFalse(self.db.execute("SELECT * FROM nba_lineup_sources").fetchall())

    @unittest.skipIf(sys.platform == "win32", "Uses the POSIX scheduler lock")
    def test_single_worker_lock_releases_after_exit(self):
        with download.exclusive(self.path):
            with self.assertRaises(BlockingIOError), download.exclusive(self.path):
                self.fail("Concurrent backfill acquired the database lock")
        with download.exclusive(self.path):
            pass

    @patch.object(download.time, "sleep")
    @patch.object(download, "get_json_with_metadata", side_effect=fetch)
    def test_late_logs_and_revised_finals_cannot_contribute(self, http, sleep):
        list(download.backfill(self.db, DAY, date(2024, 1, 4)))
        self.db.execute("UPDATE player_game_finals SET fingerprint='revision' WHERE game_id='nba:1'")
        self.db.execute("UPDATE player_game_logs SET FETCHED_AT='2024-01-11' WHERE PLAYER_ID='nba:10'")
        self.db.execute("UPDATE nba_lineup_sources SET fetched_at='2024-01-07'")
        self.assertFalse(list(lineups.archive(self.db, date.max, observed="2024-01-09T00:00:00Z")))
        self.assertEqual(len(list(lineups.archive(self.db, date.max))), 3)
