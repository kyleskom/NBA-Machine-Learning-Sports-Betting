import os
import sqlite3
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from Flask import app as web


class TestSharedForecast(unittest.TestCase):
    def test_cli_and_web_agree_on_the_same_pregame_receipt(self):
        from src.forecast import live

        now = datetime(2026, 12, 25, 23, tzinfo=timezone.utc)
        game = dict(date="2026-12-26T01:00Z", home_team="Minnesota Timberwolves",
                    away_team="Oklahoma City Thunder", status="Scheduled",
                    home_ml={"draftkings": -125}, away_ml={"draftkings": 110},
                    total={"draftkings": 220.5})
        # Exercise the shared model, team snapshots and template. Only the
        # network response and clock are synthetic.
        with patch.object(live, "datetime", wraps=datetime) as clock, \
                patch.object(live.EspnOddsProvider, "scoreboard", return_value=[dict(game, source="espn")]), \
                patch.object(live.CoversOddsProvider, "scoreboard", return_value=[dict(
                    game, source="covers", home_ml={"fanduel": -130, "betmgm": -135},
                    away_ml={"fanduel": 115, "betmgm": 120})]), \
                patch.object(live, "scoreboard", return_value=[]), \
                patch.object(live.stats, "fetch_data", side_effect=AssertionError("Unexpected network call")):
            clock.now.return_value = now
            forecast, = live.predict_today("draftkings")
            response = web.app.test_client().get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(f"{forecast['home_probability']:.1%}", response.text)
        self.assertIn(f"{forecast['over_probability']:.1%}", response.text)
        self.assertIn(forecast["model"], response.text)
        self.assertIn("Via ESPN", response.text)
        self.assertEqual(response.text.count("Via Covers"), 2)
        self.assertNotIn("Unavailable books", response.text)
        self.assertIn("PASS", response.text)


GAME = {
    "home": "Boston Celtics", "away": "Orlando Magic", "home_probability": 0.35,
    "home_odds": 140, "away_odds": -150, "total": 218.5, "over_probability": 0.52,
    "decision": "PASS", "model": "forecast-v1",
}


class TestBoard(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.predict = self.enterContext(patch.object(web, "predict_all"))
        self.enterContext(patch.dict(os.environ, RAPIDAPI_KEY=""))

    def test_away_favorite_retains_identity_without_fanduel(self):
        self.predict.return_value = {"fanduel": [], "draftkings": [GAME], "betmgm": []}
        response = self.client.get("/")
        html = " ".join(response.text.split())
        self.predict.assert_called_once_with(list(web.BOOKS))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertIn("1 matchup", html)
        self.assertIn("Orlando Magic</th> <td>-150</td> <td>65.0%</td>", html)
        self.assertIn("Boston Celtics</th> <td>+140</td> <td>35.0%</td>", html)
        self.assertIn("+8.33", html)
        self.assertIn("-16.00", html)
        self.assertIn("Over 218.5 &middot; 52.0%", html)
        self.assertIn("PASS", html)
        self.assertNotIn("team-modal", html)

    @patch.dict(os.environ, RAPIDAPI_KEY="test-only")
    def test_partial_feed_and_missing_totals(self):
        self.predict.return_value = {
            "fanduel": [dict(GAME, total=None, over_probability=None, model="<unsafe>")],
            "betmgm": [GAME],
        }
        html = self.client.get("/").text
        self.assertEqual(html.count('class="game-card"'), 1)
        self.assertIn("Unavailable books", html)
        self.assertIn("Totals unavailable", html)
        self.assertIn("&lt;unsafe&gt;", html)
        self.assertEqual(html.count('id="team-modal"'), 1)

    def test_failures_are_distinct_from_empty_slate_and_do_not_leak(self):
        self.predict.return_value = {book: [] for book in web.BOOKS}
        empty = self.client.get("/")
        self.assertEqual(empty.status_code, 200)
        self.assertIn("No upcoming games", empty.text)
        self.predict.side_effect = RuntimeError("private provider detail")
        failed = self.client.get("/")
        self.assertEqual(failed.status_code, 503)
        self.assertIn("Forecasts unavailable", failed.text)
        self.assertNotIn("private provider detail", failed.text)

    def test_unavailable_local_database_returns_the_board_error_page(self):
        self.predict.side_effect = sqlite3.OperationalError("private directory")
        response = self.client.get("/")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Forecasts unavailable", response.text)
        self.assertNotIn("private directory", response.text)


class TestPlayerData(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.get = self.enterContext(patch.object(web.requests, "get"))
        self.enterContext(patch.dict(os.environ, RAPIDAPI_KEY="test-only"))
        self.get.return_value.status_code = 200

    @patch.dict(os.environ, RAPIDAPI_KEY="")
    def test_no_key_means_no_external_calls(self):
        for path in ("/team-data/Boston%20Celtics", "/player-stats/12"):
            self.assertEqual(self.client.get(path).status_code, 503)
        self.get.assert_not_called()

    def test_invalid_requests_rejected_before_fetch(self):
        self.assertEqual(self.client.get("/team-data/nobody").status_code, 404)
        self.assertEqual(self.client.get("/player-stats/not-an-id").status_code, 400)
        self.get.assert_not_called()

    def test_no_injury_report_is_unknown(self):
        self.get.return_value.json.return_value = {
            "statusCode": 200, "body": {"roster": [{"longName": "Example", "nbaComHeadshot": "file:///tmp"}]}
        }
        data = self.client.get("/team-data/Boston%20Celtics").json
        self.assertTrue(data["success"])
        self.assertIsNone(data["players"][0]["injury"])
        self.assertIsNone(data["players"][0]["headshot"])
        self.assertIn("timeout", self.get.call_args.kwargs)
        self.assertFalse(self.get.call_args.kwargs["allow_redirects"])

    def test_feed_failure_sanitized(self):
        self.get.side_effect = web.requests.Timeout("private provider detail")
        response = self.client.get("/player-stats/12")
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("private provider detail", response.text)

    def test_recent_games_only(self):
        self.get.return_value.json.side_effect = [
            {"statusCode": 200, "body": {"longName": "Example"}},
            {"statusCode": 200, "body": {i: {"gameID": f"202601{i:02d}_A@B"} for i in range(1, 12)}},
        ]
        data = self.client.get("/player-stats/12").json
        self.assertTrue(data["success"])
        self.assertEqual(len(data["games"]), 10)
        self.assertEqual(data["games"][0]["gameID"], "20260111_A@B")
