"""Synthetic ESPN event fixtures. No keys, network or stored prices."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import patch

from src.DataProviders import EspnOddsProvider as espn
from src.forecast import live, paper


class EspnOddsTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 27, 22, tzinfo=timezone.utc)
        self.day = self.now.date()
        self.tip = self.now + timedelta(hours=4)
        self.schedule = [("LA Clippers", "Philadelphia 76ers", self.tip)]
        home = dict(id="12", displayName="Los Angeles Clippers")
        away = dict(id="20", displayName="Philadelphia 76ers")
        self.market = dict(
            provider=dict(name="DraftKings", id="100"),
            homeTeamOdds=dict(team=home), awayTeamOdds=dict(team=away),
            moneyline=dict(home=dict(close=dict(odds="+140"), open=dict(odds="+115")),
                           away=dict(close=dict(odds="-165"), open=dict(odds="-130"))),
            total=dict(over=dict(close=dict(line="o219.5")), under=dict(close=dict(line="u219.5"))),
            pointSpread=dict(home=dict(close=dict(line="+3.5", odds="-114")),
                             away=dict(close=dict(line="-3.5", odds="-106"))))
        status = dict(period=0, type=dict(state="pre", name="STATUS_SCHEDULED", completed=False))
        self.comp = dict(id="1234", date=self.tip.isoformat(), status=deepcopy(status), odds=[self.market],
                         competitors=[dict(homeAway="away", team=deepcopy(away), score="0"),
                                      dict(homeAway="home", team=deepcopy(home), score="0")])
        self.event = dict(id="1234", date=self.tip.isoformat(), status=status, competitions=[self.comp])
        self.get = self.enterContext(patch.object(espn.requests, "get"))
        self.response = self.get.return_value
        self.response.headers = {}
        self.response.status_code = 200
        self.response.json.return_value = {"events": [self.event]}
        self.sbr = self.enterContext(patch.object(live, "scoreboard", return_value=[]))
        self.covers = self.enterContext(patch.object(live.CoversOddsProvider, "scoreboard",
                                                   side_effect=RuntimeError("No Covers")))
        self.enterContext(patch.object(live, "schedule", return_value=self.schedule))
        self.clock = self.enterContext(patch.object(live, "datetime", wraps=datetime))
        self.clock.now.return_value = self.now

    def board(self, *books, **kwargs):
        return live.board(list(books) or ["draftkings"], self.now, **kwargs)

    def test_current_prices_follow_home_away_roles_and_eastern_day(self):
        row, = self.board()["draftkings"]
        self.get.assert_called_once_with(espn.URL, params={"dates": "20261227"},
                                         timeout=(3, 8), allow_redirects=False)
        self.sbr.assert_not_called()
        self.assertEqual((row["source"], row["event_id"]), ("espn", "1234"))
        self.assertEqual((row["home"], row["away"]), self.schedule[0][:2])
        self.assertEqual((row["home_odds"], row["away_odds"]), (140, -165))
        self.assertEqual((row["total"], row["home_handicap"]), (219.5, 3.5))
        self.assertIsNone(row["provider_time"])
        self.assertEqual(row["observed"], self.now.isoformat())

    def test_no_opening_line_substitution_or_cross_book_pair(self):
        other = deepcopy(self.market)
        other["provider"]["name"] = "FanDuel"
        self.comp["odds"].append(other)
        del self.market["moneyline"]["away"]["close"]
        with self.assertRaises(RuntimeError):
            self.board()
        self.assertFalse(espn.scoreboard(self.day, self.schedule))

    def test_reject_invalid_market_or_status(self):
        for target, key, value in [
                (self.event["status"]["type"], "state", "in"),
                (self.comp["status"]["type"], "completed", True),
                (self.comp["status"]["type"], "name", "STATUS_POSTPONED"),
                (self.comp["competitors"][0], "score", "2"),
                (self.comp, "timeValid", False),
                (self.comp, "id", "9876"),
                (self.comp, "odds", [self.market, self.market]),
                (self.market["homeTeamOdds"]["team"], "id", "20"),
                (self.market["awayTeamOdds"], "suspended_at", self.now.isoformat()),
                (self.market["provider"], "name", "Another Book"),
                (self.market["provider"], "active", False),
                (self.market["moneyline"], "suspended", True),
                (self.market["moneyline"]["away"], "status", "SUSPENDED"),
                (self.market["moneyline"]["home"]["close"], "locked", True),
                (self.market["moneyline"]["home"]["close"], "odds", "NaN")]:
            with self.subTest(key=key, value=value), patch.dict(target, {key: value}):
                self.assertEqual(espn.scoreboard(self.day, self.schedule), [])
        self.assertEqual(espn.scoreboard(self.day + timedelta(days=1), []), [])
        self.assertEqual(espn.scoreboard(self.day, []), [])
        self.assertEqual(espn.scoreboard(self.day, [("LA Clippers", "Philadelphia 76ers", self.now)]), [])
        self.clock.now.return_value = self.tip
        self.assertEqual(self.board(), {"draftkings": []})

    def test_bad_optional_markets_and_unrelated_events_do_not_hide_moneylines(self):
        self.response.json.return_value["events"].insert(0, {"competitions": []})
        self.market["total"]["under"]["close"]["line"] = "u221"
        self.market["pointSpread"]["away"]["suspended"] = True
        row, = self.board()["draftkings"]
        self.assertEqual(row["home_odds"], 140)
        self.assertIsNone(row["total"])
        self.assertIsNone(row["home_handicap"])

    def test_stale_or_malformed_payload_never_supplies_a_price(self):
        for headers in ({"Age": "301"}, {"Date": "Sun, 01 Jan 2012 00:00:00 GMT"}, {"Age": "?"}):
            with self.subTest(headers=headers), patch.dict(self.response.headers, headers):
                with self.assertRaises(RuntimeError):
                    self.board()
        self.response.json.return_value = {"events": {}}
        with self.assertRaises(RuntimeError):
            self.board()

    def test_no_espn_when_recording_or_another_book_is_requested(self):
        for books, recording in [(["draftkings"], True), (["fanduel"], False)]:
            with self.assertRaises(RuntimeError):
                self.board(*books, recording=recording)
        self.get.assert_not_called()

    def test_read_only_prices_cannot_enter_paper_ledger_via_python(self):
        with self.assertRaisesRegex(ValueError, "on-demand"):
            paper.record(self.board()["draftkings"], path=":memory:")

    def test_covers_prices_share_one_request_and_stay_out_of_ledger(self):
        self.covers.side_effect = None
        self.covers.return_value = [dict(home_team="LA Clippers", away_team="Philadelphia 76ers",
                                        date=self.tip.isoformat(), status="scheduled", source="covers",
                                        home_ml={"fanduel": 130, "betmgm": 135},
                                        away_ml={"fanduel": -150, "betmgm": -155})]
        result = self.board("draftkings", "fanduel", "betmgm")
        self.covers.assert_called_once_with(self.day, self.schedule)
        self.sbr.assert_not_called()
        self.assertEqual([result[b][0]["home_odds"] for b in ("draftkings", "fanduel", "betmgm")],
                         [140, 130, 135])
        with self.assertRaisesRegex(ValueError, "on-demand"):
            paper.record(result["betmgm"], path=":memory:")
        with self.assertRaises(RuntimeError):
            self.board("fanduel", recording=True)
        self.covers.assert_called_once()

    def test_secondary_feed_cannot_override_suspension_or_conflict_with_fixture(self):
        game = dict(home_team="LA Clippers", away_team="Philadelphia 76ers",
                    date=self.tip.isoformat(), status="scheduled",
                    home_ml={"draftkings": 142, "betmgm": 135}, away_ml={"draftkings": -172, "betmgm": -155})
        self.sbr.return_value = [game]
        result = self.board("draftkings", "betmgm")
        self.assertEqual(result["draftkings"][0]["home_odds"], 140)
        self.assertEqual(result["betmgm"][0]["home_odds"], 135)
        for change in (dict(away_team="Boston Celtics"), dict(date=(self.tip + timedelta(minutes=30)).isoformat())):
            with self.subTest(change=change), patch.dict(game, change):
                self.assertEqual(list(self.board("draftkings", "betmgm")), ["draftkings"])
        self.market["moneyline"]["away"]["close"]["status"] = "suspended"
        self.assertEqual(list(self.board("draftkings", "betmgm")), ["betmgm"])
        with self.assertRaisesRegex(RuntimeError, "ESPN"):
            self.board()

    def test_espn_outage_can_use_same_book_sbr_but_never_relabel_a_book(self):
        self.get.side_effect = espn.requests.Timeout()
        self.sbr.return_value = [dict(home_team="LA Clippers", away_team="Philadelphia 76ers",
                                      date=self.tip.isoformat(), status="scheduled",
                                      home_ml={"draftkings": -110}, away_ml={"draftkings": -105})]
        row, = self.board()["draftkings"]
        self.assertEqual((row["source"], row["home_odds"]), ("sbrscrape", -110))
        with self.assertRaises(RuntimeError):
            self.board("fanduel")

    def test_partial_outage_does_not_take_down_the_web_board(self):
        self.sbr.side_effect = RuntimeError("SBR unavailable")
        results = self.board("draftkings", "fanduel", "betmgm")
        self.assertEqual(list(results), ["draftkings"])
        self.assertEqual(results["draftkings"][0]["away_odds"], -165)
