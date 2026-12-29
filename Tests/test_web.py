"""Exercise the Flask routes without network access or trained artifacts."""

import os
import re
import unittest
from dataclasses import replace
from unittest.mock import Mock, call, patch

import requests

from Flask import app as web
from src.Predict.results import Prediction


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        web.fetch_game_data.cache_clear()
        self.addCleanup(web.fetch_game_data.cache_clear)
        self.predict = self.enterContext(patch.object(web, "predict_board"))
        self.enterContext(patch.dict(web.app.config, RAPIDAPI_KEY=None))
        self.game = Prediction(
            home="Boston Celtics", away="Miami Heat", home_odds=-150, away_odds=140,
            moneyline=(0.75, 0.25), total=206.5, totals=(0.289, 0.611, 0.1),
        )

    def test_fanduel_order_and_prices_survive_different_winners_and_book_order(self):
        other = Prediction(
            home="New York Knicks", away="LA Clippers", home_odds=100, away_odds=-110,
            moneyline=(0.5, 0.5), total=210, totals=(0.8, 0.1, 0.1),
        )
        home_pick = replace(self.game, moneyline=(0.4, 0.6))
        self.predict.side_effect = [[self.game, other], [other], [other, home_pick]]
        page = self.client.get("/").text
        self.assertEqual(self.predict.call_args_list, [
            call("fanduel"), call("draftkings"), call("betmgm"),
        ])
        self.assertEqual(page.count('class="game-card reveal"'), 2)
        self.assertEqual(page.count('<strong>Unavailable</strong>'), 2)
        self.assertIn('data-bs-target="#modal-miami-heat"', page)
        self.assertIn('id="modal-miami-heat" data-team="Miami Heat"', page)
        self.assertIn('style="--bar: 75.0%;"', page)
        self.assertIn('title="61.1% confidence"', page)
        board = " ".join(re.sub(r"<[^>]+>", " ", page).split())
        self.assertIn(
            "Miami Heat @ Boston Celtics Model lean Miami Heat 75.0% confidence "
            "fanduel OVER 206.5 Miami Heat +140 75.0% 80.0 Boston Celtics -150 -- -58.33 "
            "draftkings No odds for this matchup. "
            "betmgm OVER 206.5 Miami Heat +140 -- -4.0 Boston Celtics -150 60.0% 0.0 "
            "LA Clippers @ New York Knicks Model lean LA Clippers 50.0% confidence "
            "fanduel UNDER 210", board,
        )

    def test_push_and_missing_markets(self):
        push = replace(self.game, total=211, totals=(0.1, 0.1, 0.8))
        partial = replace(self.game, away_odds=None, total=None, totals=None)
        self.predict.side_effect = [[push], [partial], []]
        page = self.client.get("/").text
        self.assertIn("PUSH 211", page)
        self.assertIn('title="80.0% confidence"', page)
        self.assertNotIn("None", page)
        board = " ".join(re.sub(r"<[^>]+>", " ", page).split())
        self.assertIn("draftkings Miami Heat -- 75.0% -- Boston Celtics -150", board)

    def test_empty_slate_and_rounded_cache_boundary(self):
        self.predict.side_effect = [[], [self.game], [], [self.game], [], []]
        with patch.object(web.time, "time", return_value=299) as clock:
            first = self.client.get("/")
            self.assertEqual(first.status_code, 200)
            self.assertIn("No matchups available.", first.text)
            self.assertEqual(self.client.get("/").data, first.data)
            self.assertEqual(self.predict.call_count, 3)
            clock.return_value = 301
            self.assertIn("Miami Heat", self.client.get("/").text)
            self.assertEqual(self.predict.call_count, 6)

    def test_failed_book_is_isolated_and_retried(self):
        self.predict.side_effect = [[self.game], RuntimeError("private"), [self.game], [self.game]]
        with self.assertLogs(web.app.logger, level="WARNING") as logs:
            result = self.client.get("/")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.text.count("No odds for this matchup."), 1)
        self.assertNotIn("private", result.text + str(logs.output))
        self.assertNotIn("No odds for this matchup.", self.client.get("/").text)
        self.assertEqual(self.predict.call_args_list[-1], call("draftkings"))


class PlayerTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.request = self.enterContext(patch("Flask.players.requests.get"))
        self.enterContext(patch.dict(web.app.config, RAPIDAPI_KEY="test-only"))
        self.injury = {"designation": "Out", "description": "Left foot"}
        self.player = {
            "longName": "Test Player", "shortName": "T. Player", "nbaComHeadshot": "photo",
            "playerID": "42", "team": "LAC", "jerseyNum": "0", "injury": self.injury,
            "pos": "PG", "height": "6-1", "weight": "180", "college": "Test",
            "exp": "2", "bDay": "2000-01-01",
        }
        self.common = {
            "name": "Test Player", "headshot": "photo", "position": "PG",
            "height": "6-1", "weight": "180", "college": "Test", "experience": "2",
        }

    @staticmethod
    def response(body):
        response = Mock()
        response.json.return_value = {"statusCode": 200, "body": body}
        return response

    def test_roster_uses_server_secret_and_handles_both_clippers_names(self):
        del web.app.config["RAPIDAPI_KEY"]
        self.request.return_value = self.response({"roster": [self.player, {}]})
        with patch.dict(os.environ, RAPIDAPI_KEY="test-only"):
            for team in ("LA Clippers", "Los Angeles Clippers"):
                data = self.client.get("/team-data/" + team).get_json()
                self.assertTrue(data["success"])
                self.assertEqual(data["players"][0], {
                    **self.common, "shortName": "T. Player", "playerId": "42",
                    "jerseyNum": "0", "birthDate": "2000-01-01", "injury": "Out - Left foot",
                })
                self.assertEqual(data["players"][1]["injury"], "Healthy")
                args, kwargs = self.request.call_args
                self.assertEqual(args[0], "https://tank01-fantasy-stats.p.rapidapi.com/getNBATeamRoster")
                self.assertEqual(kwargs["params"], {"teamAbv": "LAC"})
                self.assertEqual(kwargs["headers"]["x-rapidapi-key"], "test-only")
                self.assertGreater(kwargs["timeout"], 0)

    def test_profile_preserves_injury_details_and_recent_ten_games(self):
        games = [{"gameID": f"202401{day:02d}_MIA", "pts": day} for day in range(1, 13)]
        self.request.side_effect = [
            self.response(self.player), self.response(dict(enumerate(games))),
        ]
        data = self.client.get("/player-stats/42").get_json()
        self.assertEqual(data, {
            "success": True, "games": games[::-1][:10],
            "player": {**self.common, "number": "0", "team": "LAC", "injury": self.injury},
        })
        info, history = self.request.call_args_list
        self.assertTrue(info.args[0].endswith("/getNBAPlayerInfo"))
        self.assertEqual(info.kwargs["params"], {"playerID": "42"})
        self.assertTrue(history.args[0].endswith("/getNBAGamesForPlayer"))
        self.assertEqual(history.kwargs["params"], {"playerID": "42", "season": "2024"})

    def test_unknown_team_and_no_credentials_skip_external_calls(self):
        result = self.client.get("/team-data/unknown").get_json()
        self.assertEqual(result, {"success": False, "error": "Team abbreviation not found for unknown"})
        web.app.config["RAPIDAPI_KEY"] = None
        for url in ("/team-data/Miami Heat", "/player-stats/42"):
            self.assertFalse(self.client.get(url).get_json()["success"])
        self.request.assert_not_called()

    def test_provider_errors_do_not_expose_the_key(self):
        self.request.side_effect = [
            requests.Timeout("test-only"), self.response(None),
            self.response({}), requests.HTTPError("test-only"),
        ]
        for url in ("/team-data/Miami Heat", "/player-stats/42", "/player-stats/42"):
            response = self.client.get(url)
            self.assertFalse(response.get_json()["success"])
            self.assertNotIn("test-only", response.text)
