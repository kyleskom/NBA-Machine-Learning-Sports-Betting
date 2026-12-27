"""Synthetic clock, region and rules checks, with no provider calls."""
from datetime import datetime, timedelta, timezone
import unittest

from src.markets.ny_books import BOOKS, MONEYLINE_RULES, assess, canonical_book


class NYBookTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 27, 23, tzinfo=timezone.utc)
        self.board = dict(provider="propline", http_status=200, requested_at=self.ago(3), received_at=self.ago(1))
        self.game = dict(event_id="a1", home="BOS", away="NYK", tip=self.ago(-1800), status="pregame")
        self.quote = dict(book="draftkings", provider_book="DraftKings", region="NY", rules=MONEYLINE_RULES,
                          market="moneyline", period="full_game", status="open", home_odds=-150, away_odds=130,
                          confirmed_at=self.ago(5), changed_at=None, updated_at=None)

    def ago(self, seconds):
        return (self.now - timedelta(seconds=seconds)).isoformat()

    def check(self, *, game=None, board=None, **changes):
        return assess(dict(self.quote, **changes), game or self.game, board or self.board,
                      now=self.now, accessible={"draftkings"}, rechecked=True)

    def test_only_supported_sportsbooks(self):
        self.assertEqual(next(iter(BOOKS)), "draftkings")
        self.assertEqual(len(BOOKS), 8)
        for key, label in BOOKS.items():
            self.assertEqual(canonical_book(label), key)
        for alias in ("DK", "Draft Kings NY", "draft_kings", "DraftKings Sportsbook"):
            self.assertEqual(canonical_book(alias), "draftkings")
        self.assertEqual(canonical_book("espnbet"), "thescorebet")
        for name in ("bet_rivers_co", "DraftKings Pick6", "DraftKings Predictions", "Consensus", None):
            self.assertIsNone(canonical_book(name))

    def test_comparable_prices_need_access_and_recheck(self):
        for access, reason in [(set(), "no_access"), ({"draftkings"}, "needs_recheck")]:
            result = assess(self.quote, self.game, self.board, now=self.now, accessible=access)
            self.assertTrue(result["ny_comparable"])
            self.assertEqual((result["status"], result["reason"]), ("reference", reason))
        self.assertEqual(self.check()["status"], "eligible")
        for edits, reason in [({"region": "US"}, "us_reference"), ({"rules": None}, "rules_unverified"),
                              ({"status": None}, "status_unverified")]:
            result = self.check(**edits)
            self.assertFalse(result["ny_comparable"])
            self.assertEqual((result["status"], result["reason"]), ("reference", reason))
        toa = self.check(board=dict(self.board, provider="the_odds_api"), game=dict(self.game, status=None),
                         status=None, region="US", rules=None, confirmed_at=None, updated_at=self.ago(5))
        self.assertEqual((toa["reason"], toa["ny_comparable"]), ("status_unverified", False))

    def test_incompatible_markets_and_bad_quotes_never_qualify(self):
        for key, value in [("region", "NJ"), ("region", "ON"), ("provider_book", "BetRivers"),
                           ("product", "exchange"), ("market", "spread"), ("period", "first_half"),
                           ("status", "locked"), ("status", "suspended"), ("provider_status", "closed"),
                           ("suspended_at", self.ago(1)), ("delayed", True),
                           ("historical", True), ("home_odds", None), ("away_odds", 0),
                           ("away_odds", float("inf")), ("away_odds", -550)]:
            with self.subTest(key=key, value=value):
                self.assertEqual(self.check(**{key: value})["status"], "rejected")
        for rules in ({"overtime": False}, {"void": "loss"}, {"push": "loss"}):
            self.assertEqual(self.check(rules={**MONEYLINE_RULES, **rules})["reason"], "rules_mismatch")

    def test_freshest_refresh_cannot_mask_one_stale_side_or_missing_source_time(self):
        self.assertEqual(self.check(changed_at=self.ago(86400))["age_seconds"], 5)
        self.assertEqual(self.check(confirmed_at=self.ago(120))["status"], "eligible")
        self.assertEqual(self.check(confirmed_at=self.ago(120.001), updated_at=self.ago(1))["reason"], "stale")
        result = self.check(home_confirmed_at=self.ago(121), away_confirmed_at=self.ago(2))
        self.assertEqual(result["reason"], "stale")
        for changes in [dict(confirmed_at=None, changed_at=self.ago(2)), dict(updated_at=self.ago(0)),
                        dict(home_confirmed_at=self.ago(2)), dict(confirmed_at="2026-12-27T22:59:59"),
                        dict(away_changed_at=self.ago(2)), dict(changed_at=self.ago(2))]:
            with self.subTest(changes=changes):
                self.assertEqual(self.check(**changes)["status"], "rejected")

    def test_no_post_tip_live_unknown_teams_failed_or_delayed_boards(self):
        for edits in [dict(tip=self.ago(0)), dict(status="final"), dict(status="live"), dict(completed=True),
                      dict(provider_status="postponed"), dict(home_score=12), dict(home="NYK"), dict(away="TBD")]:
            self.assertEqual(self.check(game=dict(self.game, **edits))["status"], "rejected")
        for edits in [dict(provider="sharpapi"), dict(historical=True), dict(http_status=429),
                      dict(received_at=self.ago(-1)), dict(requested_at=self.ago(0))]:
            self.assertEqual(self.check(board=dict(self.board, **edits))["status"], "rejected")
