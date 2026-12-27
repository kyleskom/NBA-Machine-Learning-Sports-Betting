"""The private board never fetches providers or shows rejected prices."""
import sqlite3
import unittest
from unittest.mock import patch

from Flask import app as web
from src.markets.ny_books import BOOKS


class NYWebTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.local = self.enterContext(patch.object(web, "ny_board"))
        self.http = self.enterContext(patch.object(web.requests.Session, "request"))
        self.predict = self.enterContext(patch.object(web, "predict_all"))
        self.board = dict(day="2026-12-27", as_of="2026-12-27T22:00:00Z", games=[], issues=[])
        self.local.return_value = self.board

    def test_empty_is_local_and_available_without_providers(self):
        response = self.client.get("/ny")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertIn("No saved games", response.text)
        self.assertIn("5:00 PM EST", response.text)
        self.assertNotIn("https://", response.text)
        day, now = self.local.call_args.args
        self.assertEqual(day, now.astimezone(web.EASTERN).date())
        self.predict.assert_not_called()
        self.http.assert_not_called()

    def test_draftkings_first_away_then_home_price_with_explicit_coverage(self):
        missing = dict(status="missing", reason="missing", age_seconds=None, region=None,
                       home_odds=None, away_odds=None, provider=None)
        books = dict.fromkeys(BOOKS, missing)
        books["draftkings"] = dict(missing, status="reference", reason="us_reference", region="US",
                                   provider="propline", away_odds=130, home_odds=-145, age_seconds=10.2)
        books["fanduel"] = dict(missing, status="rejected", reason="stale", home_odds=911, away_odds=-955)
        self.board["games"] = [dict(books=books, away="Brooklyn Nets", home="New York Knicks",
                                    tip="2026-12-28T01:00:00Z", decision="PASS", reason="no_ny", peer_count=0)]
        self.board["issues"] = ["<unsafe>"]
        html = " ".join(self.client.get("/ny").text.split())
        self.assertLess(html.index("DraftKings", html.index("<table")), html.index("FanDuel"))
        for label in BOOKS.values():
            self.assertIn(label, html)
        self.assertIn("<td>+130</td> <td>-145</td>", html)
        self.assertIn("11s", html)
        self.assertIn("8:00 PM EST", html)
        self.assertIn("0 verified NY peers", html)
        self.assertIn("&lt;unsafe&gt;", html)
        self.assertNotIn("+911", html)
        self.assertNotIn("-955", html)

    def test_public_requests_are_denied_before_accessing_private_data(self):
        for options in (dict(environ_overrides={"REMOTE_ADDR": "192.0.2.1"}),
                        dict(headers={"X-Forwarded-For": "192.0.2.1"}), dict(base_url="http://example.com")):
            self.assertEqual(self.client.get("/ny", **options).status_code, 403)
        self.assertEqual(self.client.post("/ny").status_code, 405)
        self.local.assert_not_called()

    def test_local_errors_and_legacy_navigation(self):
        self.local.side_effect = sqlite3.OperationalError("private file path")
        response = self.client.get("/ny")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private file path", response.text)
        self.predict.return_value = {book: [] for book in web.BOOKS}
        self.assertIn('href="/ny"', self.client.get("/").text)
        self.predict.assert_called_once_with(list(web.BOOKS))
        self.local.assert_called_once()
