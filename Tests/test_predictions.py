"""Offline fixtures for the provider, feature rows, terminal and Flask boundary."""

import io
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from unittest.mock import call, patch

import numpy as np
import pandas as pd
import requests

import main
from Flask import app as web
from src.DataProviders.SbrOddsProvider import SbrOddsProvider
from src.Predict.inputs import live_rest
from src.Predict.results import Matchup, predict_games
from src.Utils import tools
from src.Utils.features import TEAM, feature_names, ordered_inputs


def samples():
    return [
        ("Boston Celtics", "Miami Heat", 210.5, -150, 140),
        ("LA Clippers", "Denver Nuggets", 223, 130, -170),
    ]


def prices():
    return {
        f"{home}:{away}": {
            "under_over_odds": total,
            home: {"money_line_odds": hp}, away: {"money_line_odds": ap},
        }
        for home, away, total, hp, ap in samples()
    }


def stats():
    # Deliberately reversed team and feature order. Each row has a distinct value.
    teams = ["Denver Nuggets", "Los Angeles Clippers", "Boston Celtics", "Miami Heat"]
    return [{"headers": ["TEAM_NAME", *reversed(TEAM)],
             "rowSet": [[name, *reversed(range(i * 100, i * 100 + len(TEAM)))]
                        for i, name in enumerate(teams)]}]


def score(frame, totals, **kwargs):
    probabilities = [[.8, .1, .1], [.1, .2, .7]] if totals else [[.75, .25], [.45, .55]]
    return np.array(probabilities[:len(frame)])


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.book = self.enterContext(patch.object(main, "SbrOddsProvider")).return_value
        self.book.get_odds.return_value = prices()
        self.enterContext(patch.object(main, "get_json_data", return_value=stats()))
        clock = self.enterContext(patch.object(main, "datetime"))
        clock.today.return_value = datetime(2026, 11, 15, 12)
        schedule = pd.DataFrame({
            "Home Team": ["Miami Heat", "Boston Celtics", "LA Clippers"],
            "Away Team": ["LA Clippers", "Miami Heat", "Denver Nuggets"],
            "Date": pd.to_datetime(["2026-11-10", "2026-11-14", "2026-11-16"]),
        })
        self.enterContext(patch.object(main, "load_schedule", return_value=schedule))
        self.xgb = self.enterContext(patch.object(main.XGBoost_Runner, "probabilities", side_effect=score))
        self.nn = self.enterContext(patch.object(main.NN_Runner, "probabilities", side_effect=score))

    def invoke(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            main.main(main.parse_args(args))
        return output.getvalue()

    def test_model_flags_and_both_terminal_conventions(self):
        for flags, xgb, nn in [((), 0, 0), (("-xgb",), 2, 0), (("-nn",), 0, 2),
                               (("-A",), 2, 2), (("-xgb", "-nn", "-kc"), 2, 2)]:
            with self.subTest(flags=flags):
                self.xgb.reset_mock()
                self.nn.reset_mock()
                output = self.invoke("-odds=fanduel", *flags)
                self.assertEqual((self.xgb.call_count, self.nn.call_count), (xgb, nn))
                self.assertIn("Miami Heat (140) @ Boston Celtics (-150)", output)
                if xgb:
                    self.assertIn("Miami Heat (75.0%) vs Boston Celtics: UNDER 210.5 (80.0%)", output)
                if nn:
                    self.assertIn("Boston Celtics vs Miami Heat (75.0%): UNDER 210.5 (80.0%)", output)
                if xgb and nn:
                    self.assertLess(output.index("XGBoost"), output.index("Neural Network"))
                if xgb or nn:
                    self.assertIn("LA Clippers (55.0%) vs Denver Nuggets: PUSH 223 (70.0%)", output)
                    self.assertIn("Miami Heat EV: 80.0", output)
                    self.assertIn("Boston Celtics EV: -58.33", output)
                self.assertEqual("Fraction of Bankroll" in output, "-kc" in flags)

    def test_frame_identity_and_total_position(self):
        slate, frame = main.load_slate("fanduel")
        self.assertEqual(slate, [Matchup(*game) for game in samples()])
        self.assertEqual(list(frame), feature_names("xgb", False))
        self.assertEqual(frame[["GP", "GP.1"]].values.tolist(), [[200, 300], [100, 0]])
        self.assertEqual(frame.iloc[:, -2:].values.tolist(), [[2, 2], [6, 7]])
        rows = frame.assign(OU=[g.total for g in slate])
        self.assertEqual(ordered_inputs(rows, "xgb", True)[1, -3:].tolist(), [223, 6, 7])
        self.assertEqual(ordered_inputs(rows, "nn", True)[1, -3:].tolist(), [6, 7, 223])
        self.assertNotIn("OU", frame)

    def test_manual_strings_unknown_team_and_missing_values(self):
        payload = [{"h": {"tc": "Unknown", "tn": "Club"}, "v": {"tc": "Miami", "tn": "Heat"}},
                   {"h": {"tc": "Boston", "tn": "Celtics"}, "v": {"tc": "Miami", "tn": "Heat"}}]
        self.book.get_odds.return_value = {}
        for args in [("-xgb",), ("-nn", "-odds=fanduel")]:
            with patch.object(main, "get_todays_games_json", return_value=payload), \
                    patch("builtins.input", side_effect=["210.5", "-150", "+140"]) as prompt, \
                    patch("src.Predict.results.calculate_kelly_criterion") as kelly:
                output = self.invoke(*args)
                self.assertEqual(prompt.call_args_list, [
                    call("Boston Celtics vs Miami Heat: "), call("Boston Celtics odds: "),
                    call("Miami Heat odds: "),
                ])
                kelly.assert_not_called()
                self.assertIn("Miami Heat EV: 80.0", output)
                self.assertNotIn("Unknown", output)

    def test_manual_schedule_fallback_handles_utc_midnight_and_true_empty_slates(self):
        schedule = pd.DataFrame({
            "Date": ["2026-11-16 01:00", "2026-11-15 01:00"],
            "Home Team": ["Boston Celtics", "Denver Nuggets"],
            "Away Team": ["Miami Heat", "LA Clippers"],
        })
        with patch.object(main, "get_todays_games_json", return_value=None) as fetch, \
                patch.object(main, "datetime") as clock, \
                patch.object(main, "load_schedule", return_value=schedule), redirect_stdout(io.StringIO()):
            clock.now.return_value = datetime(2026, 11, 15, 16)
            self.assertEqual(main.resolve_games(None, None)[0], [["Boston Celtics", "Miami Heat"]])
            fetch.return_value = []
            self.assertEqual(main.resolve_games(None, None)[0], [])

    def test_web_never_prompts_and_missing_prices_are_independent(self):
        web.fetch_game_data.cache_clear()
        self.addCleanup(web.fetch_game_data.cache_clear)
        with patch("builtins.input", side_effect=AssertionError("unexpected prompt")):
            self.book.get_odds.return_value = {}
            self.assertEqual(main.predict_board("draftkings"), [])
            odds = prices()
            first = odds["Boston Celtics:Miami Heat"]
            first["under_over_odds"] = None
            first["Boston Celtics"]["money_line_odds"] = None
            self.book.get_odds.return_value = odds
            game, other = main.predict_board("betmgm")
            self.assertIsNone(game.home_ev)
            self.assertEqual(game.away_ev, 80.0)
            self.assertIsNone(game.ou_pick)
            self.assertEqual(other.ou_pick, "UNDER")
            self.assertEqual(self.xgb.call_args.args[0]["OU"].tolist(), [223])
            html = web.app.test_client().get("/").text
            self.assertEqual(html.count("UNDER 223"), 3)
            self.assertIn("+140", html)
            self.assertNotIn("None", html)

    def test_unavailable_slate_and_unknown_teams(self):
        self.book.get_odds.return_value = {"Unknown:Team": {}}
        self.assertIn("No games found", self.invoke("-xgb", "-odds=fanduel"))
        self.book.get_odds.return_value = prices()
        with patch.object(main, "get_json_data", return_value={}):
            self.assertIn("No games found", self.invoke("-xgb", "-odds=fanduel"))
        self.xgb.assert_not_called()

    def test_old_runner_interfaces_accept_manual_prices_and_partial_lines(self):
        pairs = [g[:2] for g in samples()]
        data, totals, frame, home, away = main.create_todays_games_data(
            pairs, tools.to_data_frame(stats()), prices(), main.load_schedule(), datetime(2026, 11, 15)
        )
        self.assertEqual((data.shape, totals, home, away), ((2, 106), [210.5, 223], [-150, 130], [140, -170]))
        with redirect_stdout(io.StringIO()) as output:
            main.run_models(data, data, [None, 223], frame, pairs, ["-150", None],
                            ["140", -170], main.parse_args(["-xgb", "-nn", "-kc"]))
        self.assertIn("Total unavailable", output.getvalue())
        self.assertIn("LA Clippers EV: unavailable", output.getvalue())
        self.assertIn("Miami Heat EV: 80.0 Fraction of Bankroll: 57.14%", output.getvalue())

    def test_tie_and_unrounded_confidence(self):
        games, frame = main.load_slate("fanduel")
        def custom(rows, totals):
            return [[0, .6, .4]] * len(rows) if totals else [[.5, .5], [.47777, .52223]]
        first, second = predict_games(games, frame, custom)
        self.assertEqual(first.winner, first.away)
        self.assertEqual(second.ou_pick, "OVER")
        self.assertEqual(second.moneyline[1], .52223)
        self.assertAlmostEqual(second.confidence, 52.223)
        with self.assertRaises(ValueError):
            predict_games(games, frame.iloc[:1], custom)
        with self.assertRaises(ValueError):
            predict_games(games, frame, lambda *_: [[np.nan, 1]] * 2)


class TestProvider(unittest.TestCase):
    def test_clippers_and_empty_book(self):
        row = {"home_team": "Los Angeles Clippers", "away_team": "Denver Nuggets",
               "home_ml": {"fanduel": 130}, "away_ml": {"fanduel": -170}, "total": {"fanduel": 223}}
        self.assertEqual(SbrOddsProvider(games=[row]).get_odds()["LA Clippers:Denver Nuggets"],
                         prices()["LA Clippers:Denver Nuggets"])
        missing = SbrOddsProvider("wynn", [row]).get_odds()["LA Clippers:Denver Nuggets"]
        self.assertIsNone(missing["under_over_odds"])
        self.assertIsNone(missing["LA Clippers"]["money_line_odds"])

    def test_api_decoding_and_empty_responses(self):
        with patch.object(tools.requests, "get") as get:
            get.return_value.json.return_value = {"resultSets": stats()}
            self.assertEqual(len(tools.to_data_frame(tools.get_json_data("url"))), 4)
            get.return_value.json.return_value = {"gs": {"g": [1]}}
            self.assertEqual(tools.get_todays_games_json("url"), [1])
            get.return_value.json.side_effect = ValueError
            with redirect_stdout(io.StringIO()):
                self.assertTrue(tools.to_data_frame(tools.get_json_data("url")).empty)
                get.side_effect = requests.Timeout
                self.assertIsNone(tools.get_todays_games_json("url"))
        for missing in (None, [], {}, [None]):
            self.assertTrue(tools.to_data_frame(missing).empty)

    def test_schedule_excludes_future_tip_and_retains_live_plus_one(self):
        schedule = pd.DataFrame({"Home Team": ["LA Clippers", "To be announced"],
                                 "Away Team": ["Miami Heat", "To be announced"],
                                 "Date": pd.to_datetime(["2026-11-01 21:00", "2026-11-02 23:00"])})
        self.assertEqual(live_rest(schedule, datetime(2026, 11, 2, 16)),
                         {"LA Clippers": 1, "Miami Heat": 1})

    def test_malformed_and_extreme_prices_leave_other_markets_usable(self):
        from src.Utils.Kelly_Criterion import calculate_kelly_criterion

        for invalid in [0, "+2", -99, None, float("nan"), 1.8, "OFF"]:
            game = Matchup.from_prices("Home", "Away", "201.5", invalid, "-120")
            self.assertIsNone(game.home_odds)
            self.assertEqual((game.total, game.away_odds), (201.5, -120))
        self.assertEqual(calculate_kelly_criterion(-50000, .6), 0)
