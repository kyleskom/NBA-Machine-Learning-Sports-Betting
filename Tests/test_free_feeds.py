"""Synthetic boards shaped like the two published bulk /odds responses."""
from copy import deepcopy
import gzip
from hashlib import sha256
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch

import requests
from urllib3.response import HTTPResponse

from src.markets import free_feeds as feeds
from src.markets.normalize import stamp

SEEN = "2026-12-27T20:00:02.001234Z"
OLD = "2026-12-27T19:10:00Z"
START = "2026-12-27T20:00:03Z"
END = "2026-12-27T20:00:04Z"
DAILY = {"X-Daily-Limit": "1000", "X-Daily-Used": "15", "X-Daily-Remaining": "985"}
MONTHLY = {"X-Requests-Used": "2", "X-Requests-Remaining": "498.0", "X-Requests-Last": "1"}
PROPLINE = [{
    "id": "123", "sport_key": "basketball_nba", "home_team": "Los Angeles Clippers",
    "away_team": "New York Knicks", "home_team_id": "nba:1610612746",
    "away_team_id": "nba:1610612752", "commence_time": "2026-12-27T20:30:00Z",
    "live": False, "is_outright": False, "last_update": SEEN, "merged_from_event_ids": ["111"],
    "bookmakers": [{
        "key": "draftkings", "title": "DraftKings", "last_update": SEEN,
        "pregame_only": False, "book_event_id": "987", "markets": [{
            "key": "h2h", "last_update": SEEN, "period": None, "suspended_at": None,
            "team": None, "line_type": "main", "outcomes": [
                {"name": "LA Clippers", "side": "home", "price": -145, "point": None,
                 "last_seen_at": SEEN, "last_change_at": OLD, "book_updated_at": None},
                {"name": "NY Knicks", "side": "away", "price": 125.0, "point": None,
                 "last_seen_at": SEEN, "last_change_at": "2026-12-27T19:00:00Z"},
            ]}]}]}]
ODDS_API = [{
    "id": "abc", "sport_key": "basketball_nba", "sport_title": "NBA",
    "commence_time": "2026-12-27T20:30:00Z", "home_team": "LA Clippers",
    "away_team": "New York Knicks", "bookmakers": [{
        "key": "espnbet", "title": "theScore Bet", "last_update": SEEN,
        "markets": [{"key": "h2h", "last_update": OLD, "outcomes": [
            {"name": "New York Knicks", "price": 110},
            {"name": "Los Angeles Clippers", "price": -120}]}]}]}]


def _response(data, status=200, **headers):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers)
    response.raw = HTTPResponse(body=BytesIO(data), preload_content=False)
    return response


def _fetch(provider, get):
    with patch.object(feeds, "os") as env:
        env.getenv.return_value = "synthetic-test-token"
        return feeds.fetch(provider, opt_in=True, reservation=1, http_get=get,
                           clock=iter((START, END)).__next__)


class Adapters(unittest.TestCase):
    def test_propline_unchanged_prices_have_separate_observation_clock(self):
        game, = feeds.parse("propline", PROPLINE)
        q, = game["quotes"]
        self.assertEqual((game["status"], q["status"]), ("pregame", "open"))
        self.assertEqual((q["home_odds"], q["away_odds"]), (-145, 125))
        self.assertEqual((q["market"], q["period"]), ("moneyline", "full_game"))
        self.assertEqual((q["region"], q["rules"]), ("US", None))
        self.assertEqual(q["confirmed_at"], stamp(SEEN))
        self.assertEqual(q["updated_at"], stamp(SEEN))
        self.assertEqual(q["changed_at"], stamp(OLD))
        self.assertEqual(q["book_event_id"], "987")

    def test_odds_api_unknown_status_and_market_time_over_bookmaker_time(self):
        board = deepcopy(ODDS_API)
        game, = feeds.parse("the_odds_api", board)
        q, = game["quotes"]
        self.assertEqual((q["provider_book"], q["book"]), ("espnbet", "thescorebet"))
        self.assertEqual((q["home_odds"], q["away_odds"]), (-120, 110))
        self.assertEqual((q["confirmed_at"], q["bookmaker_updated_at"]), (stamp(OLD), stamp(SEEN)))
        self.assertIsNone(q["changed_at"])
        self.assertIsNone(q["status"])
        self.assertIsNone(game["status"])
        self.assertIsNone(game["live"])
        del board[0]["bookmakers"][0]["markets"][0]["last_update"]
        q, = feeds.parse("the_odds_api", board)[0]["quotes"]
        self.assertIsNone(q["confirmed_at"])
        self.assertIsNone(q["updated_at"])

    def test_stale_leg_withdrawn_frozen_and_closed(self):
        for level, fields, expected in [
            (0, {"pregame_only": True}, "frozen"),
            (1, {"suspended_at": OLD}, "suspended"),
            (1, {"status": "closed"}, "closed"),
            (2, {"suspended": True}, "suspended"),
            (2, {"suspended_at": OLD}, "suspended"),
            (2, {"active": False}, "closed"),
            (2, {"last_seen_at": OLD}, "unavailable"),
            (2, {"last_seen_at": None}, None),
            (2, {"last_seen_at": END}, "invalid_timestamp"),
            (2, {"name": "New York Knicks"}, "invalid_pair"),
            (2, {"side": "away"}, "invalid_pair"),
        ]:
            with self.subTest(fields=fields):
                data = deepcopy(PROPLINE)
                book = data[0]["bookmakers"][0]
                market = book["markets"][0]
                (book, market, market["outcomes"][0])[level].update(fields)
                q, = feeds.parse("propline", data)[0]["quotes"]
                self.assertEqual(q["status"], expected)
        data[0]["status"] = "final"
        self.assertEqual(feeds.parse("propline", data)[0]["status"], "final")

    def test_missing_and_contradictory_fields_do_not_imply_open(self):
        data = deepcopy(PROPLINE)
        market = data[0]["bookmakers"][0]["markets"][0]
        del market["suspended_at"]
        del data[0]["live"]
        market["outcomes"][0]["price"] = -110.5
        game, = feeds.parse("propline", data)
        quote, = game["quotes"]
        self.assertIsNone(game["status"])
        self.assertIsNone(quote["status"])
        self.assertIsNone(quote["home_odds"])
        data[0]["home_score"] = 42
        self.assertEqual(feeds.parse("propline", data)[0]["status"], "live")

    def test_preserve_event_and_book_state_for_pregame_gate(self):
        data = deepcopy(PROPLINE)
        data[0].update(completed=True, home_score=100, away_score=85)
        data[0]["bookmakers"][0].update(live=True, status="closed")
        game, = feeds.parse("propline", data)
        quote, = game["quotes"]
        self.assertTrue(game["completed"])
        self.assertFalse(game["live"])
        self.assertEqual((game["status"], game["home_score"], game["away_score"]), ("final", 100, 85))
        self.assertEqual(quote["book_status"], "closed")
        self.assertTrue(quote["book_live"] and quote["live"])
        self.assertNotEqual(quote["status"], "open")

    def test_no_other_products_paid_books_or_ny_inference(self):
        data = deepcopy(PROPLINE)
        book = data[0]["bookmakers"][0]
        book["markets"].extend([{"key": "spreads"}, {"key": "h2h", "period": "h1"}])
        data[0]["bookmakers"] = [dict(book, key=k) for k in
                                 ("betmgm", "thescorebet", "caesars", "circa", "bet365")]
        self.assertEqual([q["region"] for q in feeds.parse("propline", data)[0]["quotes"]],
                         ["NJ", "ON"])
        data[0]["bookmakers"] = [dict(book, state=state) for state in ("NY", "PA")]
        self.assertEqual([q["region"] for q in feeds.parse("propline", data)[0]["quotes"]],
                         ["US", "PA"])
        data[0]["bookmakers"] = [dict(book, key="fanatics"), dict(book, key="williamhill_us")]
        self.assertFalse(feeds.parse("the_odds_api", data)[0]["quotes"])

    def test_explicitly_incompatible_contracts_never_become_full_game_moneylines(self):
        for level, fields in [("book", {"product": "exchange"}), ("market", {"line_type": "alternate"}),
                              ("market", {"rules": {"overtime": False}}), ("market", {"team": "NYK"}),
                              ("leg", {"overtime": False}), ("leg", {"period": "first_half"})]:
            with self.subTest(level=level, fields=fields):
                data = deepcopy(PROPLINE)
                book = data[0]["bookmakers"][0]
                market = book["markets"][0]
                book["markets"].append(deepcopy(market))
                {"book": book, "market": market, "leg": market["outcomes"][0]}[level].update(fields)
                game, = feeds.parse("propline", data)
                self.assertEqual(len(game["quotes"]), 0 if level == "book" else 1)

    def test_invalid_payloads(self):
        for invalid in ({}, [None], PROPLINE * 2, [dict(PROPLINE[0], sport_key="baseball_mlb")],
                        [dict(PROPLINE[0], home_team_id="nba:1610612752")],
                        [dict(PROPLINE[0], commence_time="2026-12-27T20:30:00")]):
            with self.assertRaises(feeds.FeedError):
                feeds.parse("propline", invalid)
        self.assertEqual(feeds.parse("propline", []), [])


class Client(unittest.TestCase):
    def test_guards_precede_env_and_http(self):
        get = Mock()
        with patch.object(feeds, "os") as env:
            for enabled, reserved in [(False, 1), (True, None), (True, True), (True, 0)]:
                with self.assertRaises(feeds.FeedError):
                    feeds.fetch("propline", opt_in=enabled, reservation=reserved, http_get=get)
            with patch.object(feeds.permissions, "load", return_value={}):
                with self.assertRaises(PermissionError):
                    feeds.fetch("propline", opt_in=True, reservation=1, http_get=get)
            env.getenv.assert_not_called()
            env.getenv.return_value = None
            with self.assertRaises(feeds.FeedError):
                feeds.fetch("propline", opt_in=True, reservation=1, http_get=get)
        get.assert_not_called()

    def test_single_bounded_compressed_poll(self):
        for provider, payload in zip(feeds.PROVIDERS, (PROPLINE, ODDS_API)):
            raw = json.dumps(payload).encode()
            zipped = gzip.compress(raw)
            quota = DAILY if provider == "propline" else MONTHLY
            get = Mock(return_value=_response(zipped, **{"Content-Encoding": "gzip", "Age": "0",
                "X-Cache": "MISS", **quota,
                "Set-Cookie": "private", "Date": "synthetic-test-token"}))
            board = _fetch(provider, get)
            get.assert_called_once()
            url, = get.call_args.args
            kwargs = get.call_args.kwargs
            self.assertTrue(url.rstrip("/").endswith("/sports/basketball_nba/odds"))
            self.assertEqual(kwargs["headers"]["X-API-Key"], "synthetic-test-token")
            self.assertNotIn("synthetic-test-token", url + str(kwargs["params"]) + str(board))
            self.assertFalse(kwargs["allow_redirects"])
            self.assertTrue(kwargs["stream"])
            self.assertEqual(kwargs["params"]["markets"], "h2h")
            self.assertLessEqual(len(kwargs["params"]["bookmakers"].split(",")), 10)
            self.assertEqual((board["requested_at"], board["received_at"]), (stamp(START), stamp(END)))
            self.assertEqual(board["bytes_received"], len(zipped))
            self.assertEqual(board["sha256"], sha256(raw).hexdigest())
            self.assertNotIn("set-cookie", board["headers"])
            for k, v in quota.items():
                self.assertEqual(board["headers"][k.lower()], v)
            self.assertEqual(board["cache_status"], "MISS")

    def test_equivalent_daily_headers_and_empty_monthly_poll(self):
        for label in ("RateLimit", "X-RateLimit"):
            headers = {label + "-Limit": "1000", label + "-Remaining": "0"}
            result = _fetch("propline", Mock(return_value=_response(b"[]", **headers)))
            self.assertEqual(result["games"], [])
        headers = {**MONTHLY, "X-Requests-Last": "0"}
        result = _fetch("the_odds_api", Mock(return_value=_response(b"[]", **headers)))
        self.assertEqual(result["games"], [])

    def test_no_retry_on_quota_redirect_failure_or_paid_plan(self):
        for provider, status, headers in [
            ("propline", 429, {"Retry-After": "30"}),
            ("propline", 401, {}),
            ("the_odds_api", 403, {}),
            ("propline", 302, {"Location": "https://example.org"}),
            ("propline", 200, {}),
            ("propline", 200, {"X-Daily-Limit": "1000"}),
            ("propline", 200, {**DAILY, "X-Daily-Limit": "5000"}),
            ("propline", 200, {**DAILY, "X-RateLimit-Remaining": "984"}),
            ("propline", 200, {**DAILY, "X-Daily-Used": "10"}),
            ("the_odds_api", 200, {}),
            ("the_odds_api", 200, {**MONTHLY, "X-Requests-Last": "2"}),
            ("the_odds_api", 200, {**MONTHLY, "X-Requests-Used": "499.3"}),
            ("the_odds_api", 200, {**MONTHLY, "X-Requests-Used": "3"})
        ]:
            get = Mock(return_value=_response(b"[]", status, **headers))
            with self.assertRaises(feeds.FeedError) as error:
                _fetch(provider, get)
            self.assertEqual(error.exception.http_status, status)
            self.assertEqual(error.exception.stop, status != 302)
            self.assertEqual(error.exception.bytes_received, 2)
            if status == 429:
                self.assertEqual(error.exception.headers["retry-after"], "30")
            get.assert_called_once()

    def test_transport_and_invalid_bodies_are_redacted_and_bounded(self):
        with patch.object(feeds, "MAX_BYTES", 50):
            for get, size in [
                (Mock(side_effect=requests.Timeout("synthetic-test-token")), 50),
                (Mock(return_value=_response(b"synthetic-test-token", **DAILY)), 20),
                (Mock(return_value=_response(b" " * 51, **DAILY)), 51),
                (Mock(return_value=_response(gzip.compress(b" " * 60 + b"[]"),
                       **{"Content-Encoding": "gzip", **DAILY})), len(gzip.compress(b" " * 60 + b"[]")))
            ]:
                with self.assertRaises(feeds.FeedError) as error:
                    _fetch("propline", get)
                self.assertNotIn("synthetic-test-token", str(error.exception))
                self.assertEqual(error.exception.bytes_received, size)
                self.assertFalse(error.exception.stop)
                get.assert_called_once()
