"""Exercise comparison output without contacting a sportsbook or writing a ledger."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

import main


def quote(book, source, **fields):
    row = dict(book=book, source=source, away="Boston Celtics", home="Miami Heat",
               tip="2026-12-28T00:00:00Z", model="v1", away_odds=110, home_odds=-125,
               home_probability=.54, total=None, paper_side="pass", decision="PASS")
    return dict(row, **fields)


class CompareCLI(unittest.TestCase):
    def setUp(self):
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.compare = self.enterContext(patch.object(main.live, "predict_all"))
        self.single = self.enterContext(patch.object(main.live, "predict_today"))
        self.enterContext(patch.object(main, "legacy", side_effect=AssertionError("unexpected legacy call")))
        self.enterContext(patch.object(main.paper, "record", side_effect=AssertionError("unexpected write")))
        self.enterContext(patch.object(main.paper, "settle", side_effect=AssertionError("unexpected settlement")))

    def test_all_prices_group_by_game_and_preserve_each_source(self):
        self.compare.return_value = {
            "fanduel": [quote("fanduel", "covers", tip="2026-12-27T19:00:00-05:00")],
            "betmgm": [quote("betmgm", "sbrscrape")],
            "draftkings": [quote("draftkings", "espn", home="Chicago Bulls", away="Utah Jazz",
                                 tip="2026-12-28T02:00:00Z"), quote("draftkings", "espn")],
        }
        main.cli(["-odds=all"])
        self.compare.assert_called_once_with(["draftkings", "fanduel", "betmgm"], injuries=False, families=[])
        self.single.assert_not_called()
        text = self.stdout.getvalue()
        self.assertEqual(text.count("Boston Celtics @ Miami Heat"), 1)
        labels = ["Boston Celtics @ Miami Heat", "07:00 PM EST", "DraftKings via ESPN",
                  "FanDuel via Covers", "BetMGM via sbrscrape", "Utah Jazz @ Chicago Bulls"]
        positions = [text.index(label) for label in labels]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(self.stderr.getvalue(), "Utah Jazz @ Chicago Bulls has no usable prices from FanDuel, BetMGM.\n")

    def test_partial_suspension_is_explicit_without_inventing_a_json_price(self):
        game = dict(away="Orlando Magic", home="Houston Rockets")
        self.compare.return_value = {
            "draftkings": [quote("draftkings", "espn")],
            "fanduel": [quote("fanduel", "covers"), quote("fanduel", "covers", **game)],
            "betmgm": [quote("betmgm", "covers"), quote("betmgm", "covers", **game)],
        }
        main.cli(["-odds=all", "--json"])
        self.assertEqual(len(json.loads(self.stdout.getvalue())), 5)
        self.assertEqual(self.stderr.getvalue(), "Orlando Magic @ Houston Rockets has no usable prices from DraftKings.\n")

    def test_partial_coverage_and_multiple_injury_models_leave_json_clean(self):
        predictions = [quote("fanduel", "covers", model=model, injury_status="applied")
                       for model in ("injuries-xgb", "injuries-neural")]
        self.compare.return_value = {"betmgm": [], "fanduel": predictions}
        main.cli(["--odds", "all", "--json", "--injuries", "-A"])
        self.compare.assert_called_once_with(["draftkings", "fanduel", "betmgm"],
                                             injuries=True, families=["xgb", "neural"])
        self.assertEqual(json.loads(self.stdout.getvalue()), predictions)
        self.assertIn("DraftKings, BetMGM", self.stderr.getvalue())

    def test_empty_slate_is_not_a_provider_failure(self):
        self.compare.return_value = {book: [] for book in main.BOOKS}
        main.cli(["--odds", "all", "--json"])
        self.assertEqual(json.loads(self.stdout.getvalue()), [])
        self.assertEqual(self.stderr.getvalue(), "")

    def test_ledger_and_legacy_options_are_rejected_before_pricing(self):
        for option in ("--record", "--settle", "-xgb", "-nn", "-A"):
            with self.subTest(option=option), self.assertRaises(SystemExit) as error:
                main.cli(["-odds=all", option])
            self.assertEqual(error.exception.code, 2)
        self.compare.assert_not_called()
        self.single.assert_not_called()

    def test_single_book_still_uses_predict_today(self):
        self.single.return_value = [quote("draftkings", "espn")]
        main.cli(["-odds=draftkings"])
        self.single.assert_called_once_with("draftkings", injuries=False, families=[], recording=False)
        self.compare.assert_not_called()
        self.assertIn("Boston Celtics @ Miami Heat  |  DraftKings via ESPN", self.stdout.getvalue())
