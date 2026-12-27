"""Synthetic full-board replay. Explicit NY offers here test a future verified feed."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.forecast import paper
from src.markets import free_budget, free_feeds, ny_capture as capture, ny_worker as worker
from src.markets.normalize import stamp
from src.markets.ny_books import MONEYLINE_RULES

TIP = datetime(2027, 1, 15, 23, tzinfo=timezone.utc)
DAY = TIP.date()
REVIEW = TIP - timedelta(minutes=30)
SLATE = [dict(event="1", home="NYK", away="MIA", tip=stamp(TIP)),
         dict(event="2", home="BKN", away="BOS", tip=stamp(TIP))]


def quote(when, book="DraftKings", **values):
    row = dict(book=book, provider_book=book, region="NY", status="open", home_odds=-120, away_odds=110,
               market="moneyline", period="full_game", rules=MONEYLINE_RULES, confirmed_at=stamp(when))
    return dict(row, **values)


def board(when, *pairs, provider="propline", **values):
    games = [dict(game, event_id=game["event"], status="pregame", quotes=prices)
             for game, prices in zip(SLATE, pairs)]
    return dict(dict(provider=provider, games=games, http_status=200, headers={},
                     requested_at=stamp(when - timedelta(milliseconds=100)), received_at=stamp(when),
                     bytes_received=123, sha256=str(when)), **values)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.db = capture.connect(":memory:")
        self.addCleanup(self.db.close)
        self.enterContext(patch.object(capture, "fixtures", return_value=SLATE))

    def save(self, *args, **kwargs):
        return capture.record(self.db, DAY, board(*args, **kwargs))

    def game(self, when=REVIEW, index=0):
        return capture.replay(self.db, DAY, when)["games"][index]

    def test_three_books_and_independent_peers_are_different_checks(self):
        prices = [quote(REVIEW, name) for name in ("DraftKings", "FanDuel", "BetMGM")]
        self.save(REVIEW, prices)
        self.save(REVIEW, [quote(REVIEW, "draftkings"), quote(REVIEW, "Fanatics")], provider="the_odds_api")
        first = self.game()
        self.assertEqual(first["peer_count"], 3)
        self.assertEqual(len(first["observed"]), 4)
        self.assertEqual(first["books"]["fanduel"]["reason"], "no_access")
        self.assertEqual(first["decision"], "PASS")
        report = capture.coverage(self.db, DAY, REVIEW)
        self.assertEqual(report["counts"]["three_books"], 1)
        self.assertEqual(report["counts"]["target_plus_three"], 1)
        self.assertEqual(report["counts"]["due"], 2)
        self.assertFalse(report["target_met"])
        self.assertEqual(self.game(index=1)["reason"], "missing_event")

    def test_generic_boards_can_never_confirm_ny_access(self):
        before = REVIEW - timedelta(seconds=60)
        for t in (before, REVIEW):
            self.save(t, [quote(t, k, region="US", rules=None) for k in ("DraftKings", "FanDuel", "BetMGM")])
        self.assertEqual(self.game()["reason"], "us_reference")
        self.assertFalse(self.game()["target_plus_three"])
        self.assertEqual(self.game()["peer_count"], 0)
        self.assertEqual(capture.coverage(self.db, DAY, REVIEW)["counts"]["three_books"], 1)

    def test_window_retains_frozen_slate_after_calendar_removes_it(self):
        self.save(REVIEW, error="provider_failure")
        later = {DAY + timedelta(days=i): [dict(SLATE[0], tip=stamp(TIP + timedelta(days=i)))]
                 for i in range(1, 15)}
        with patch.object(capture.store, "calendar", return_value=later), \
                patch.object(capture, "fixtures", side_effect=later.__getitem__):
            report = capture.window(self.db, DAY, REVIEW)
        self.assertEqual(report["slates"][0]["day"], str(DAY))
        self.assertEqual(report["slates"][-1]["day"], str(DAY + timedelta(days=13)))
        self.assertEqual(report["counts"]["due"], 2)
        self.assertEqual(report["counts"]["scheduled"], 15)

    def test_poll_or_other_game_cannot_confirm_old_pair(self):
        before = REVIEW - timedelta(seconds=60)
        self.save(before, [quote(before)], [quote(before)])
        self.save(REVIEW, [quote(REVIEW)], [quote(before)])
        self.assertEqual(self.game()["reason"], "verified")
        self.assertEqual(self.game(index=1)["reason"], "needs_recheck")
        self.assertEqual(self.game(before)["reason"], "needs_recheck")
        self.assertEqual(self.game(REVIEW + timedelta(seconds=121))["reason"], "stale")
        self.assertEqual(capture.coverage(self.db, DAY, REVIEW)["counts"]["rechecked"], 1)

    def test_duplicate_delivery_keeps_a_fresh_verification_without_counting_another(self):
        displayed = REVIEW - timedelta(seconds=55)
        confirmed = REVIEW - timedelta(seconds=20)
        self.save(displayed, [quote(displayed)])
        self.save(confirmed, [quote(confirmed)])
        self.assertEqual(self.game(confirmed)["reason"], "verified")
        self.save(REVIEW, [quote(confirmed)], [quote(REVIEW)])
        self.assertEqual(self.game()["reason"], "verified")
        self.assertEqual(capture.diagnostics(self.db, DAY, REVIEW)["propline"]["rechecks"], 1)
        self.assertEqual(self.game(confirmed + timedelta(seconds=121))["reason"], "stale")

    def test_matched_us_prices_compare_both_sides_without_double_counting(self):
        before = REVIEW - timedelta(seconds=40)
        for t in (before, REVIEW):
            self.save(t, [quote(t, region="US"), quote(t, "FanDuel", region="US")])
        self.save(REVIEW, [quote(REVIEW, region="US", status=None),
                           quote(REVIEW, "FanDuel", region="US", away_odds=105, status=None)],
                  provider="the_odds_api")
        self.assertEqual(self.game()["reason"], "us_reference")
        report = capture.coverage(self.db, DAY, REVIEW)
        self.assertEqual(report["us_overlap"], {"agree": 1, "disagree": 1})
        self.assertEqual(report["providers"]["propline"]["same_price"], 2)
        self.assertEqual(report["counts"]["rechecked"], 0)
        self.assertEqual(report["counts"]["three_books"], 0)

    def test_same_offer_and_two_new_observations_are_required(self):
        before = REVIEW - timedelta(seconds=40)
        self.save(before, [quote(before, book_event_id="original")], [quote(before)])
        self.save(REVIEW, [quote(REVIEW, book_event_id="replacement")],
                  [quote(REVIEW, home_confirmed_at=stamp(REVIEW), away_confirmed_at=stamp(before))])
        for i in range(2):
            self.assertEqual(self.game(index=i)["reason"], "needs_recheck")

    def test_early_move_then_reversal_cannot_confirm_the_original(self):
        for seconds, price in ((-40, -120), (-20, -130), (0, -120)):
            t = REVIEW + timedelta(seconds=seconds)
            self.save(t, [quote(t, home_odds=price)])
        self.assertEqual(self.game()["reason"], "needs_recheck")

    def test_price_change_clock_prevents_confirmation_of_a_round_trip(self):
        before = REVIEW - timedelta(seconds=60)
        self.save(before, [quote(before)])
        self.save(REVIEW, [quote(REVIEW, changed_at=stamp(REVIEW - timedelta(seconds=10)))])
        self.assertEqual(self.game()["reason"], "needs_recheck")

    def test_cross_feed_price_change_and_suspension_break_continuity(self):
        for seconds in (-50, -15):
            t = REVIEW + timedelta(seconds=seconds)
            self.save(t, [quote(t)], [quote(t)])
        self.save(REVIEW, [quote(REVIEW, home_odds=-130)], [quote(REVIEW, status="suspended")],
                  provider="the_odds_api")
        self.assertEqual(self.game()["reason"], "needs_recheck")
        self.assertEqual(self.game()["books"]["draftkings"]["home_odds"], -130)
        self.assertEqual(self.game(index=1)["reason"], "not_open")
        self.save(REVIEW + timedelta(seconds=5), provider="the_odds_api")
        t = REVIEW + timedelta(seconds=45)
        self.save(t, [quote(t)], [quote(t)])
        for i in range(2):
            self.assertEqual(self.game(t, i)["reason"], "needs_recheck")
            self.assertEqual(self.game(REVIEW - timedelta(seconds=1), i)["reason"], "verified")

    def test_final_without_any_prices_overrides_subsequent_open_board(self):
        earlier = REVIEW - timedelta(seconds=45)
        self.save(earlier, [quote(earlier)])
        final = board(REVIEW, [], provider="the_odds_api")
        final["games"][0].update(status="final")
        capture.record(self.db, DAY, final)
        later = REVIEW + timedelta(seconds=10)
        self.save(later, [quote(later)])
        for t in (REVIEW, later):
            self.assertEqual(self.game(t)["reason"], "not_pregame")

    def test_placeholder_fixture_does_not_lose_the_other_game(self):
        events = [dict(SLATE[0], home="To be announced"), SLATE[1]]
        capture.record(self.db, DAY, board(REVIEW, [], [quote(REVIEW)]), scheduled=events)
        self.assertEqual(self.game()["reason"], "unresolved_fixture")
        self.assertEqual(self.game(index=1)["reason"], "needs_recheck")
        self.assertEqual(capture.coverage(self.db, DAY, REVIEW)["counts"]["due"], 2)

    def test_first_unfavorable_recheck_survives_recovery(self):
        before = REVIEW - timedelta(seconds=50)
        after = REVIEW + timedelta(seconds=60)
        self.save(before, [quote(before)])
        self.save(REVIEW, [quote(REVIEW, home_odds=-130)])
        self.save(after, [quote(after)])
        result = self.game()["books"]["draftkings"]
        self.assertEqual(result["change"], "changed")
        self.assertFalse(result["recheck"]["same_price"])
        self.assertEqual(result["recheck"]["observed_prices"], [-130, 110])
        self.assertEqual(result["reason"], "needs_recheck")
        self.assertEqual(self.game(after)["reason"], "needs_recheck")

    def test_suspension_gap_access_and_stale_cache_invalidate_old_offer(self):
        t = REVIEW - timedelta(seconds=90)
        self.save(t, [quote(t)])
        self.save(REVIEW, [quote(REVIEW, status="suspended")])
        self.assertEqual(self.game()["reason"], "not_open")
        t = REVIEW + timedelta(seconds=45)
        self.save(t, [quote(t)])
        self.assertEqual(self.game(t)["reason"], "needs_recheck")
        later = t + timedelta(seconds=40)
        capture.record(self.db, DAY, board(later, [quote(later), quote(later, "FanDuel")]), access=["FanDuel"])
        self.assertEqual(self.game(later)["reason"], "no_access")
        self.assertEqual(self.game(t)["reason"], "needs_recheck")
        later += timedelta(seconds=30)
        self.save(later, [quote(later)], headers={"cf-cache-status": "HIT"})
        self.assertEqual(self.game(later)["reason"], "cached_response")

    def test_rejected_events_and_empty_refreshes_stay_in_the_denominator(self):
        for index, (updates, expected) in enumerate([
                (dict(tip=None), "tip_changed"), (dict(tip=stamp(TIP + timedelta(minutes=5))), "tip_changed"),
                (dict(home="MIA", away="NYK"), "sides_reversed"), (dict(status="final"), "not_pregame")]):
            t = REVIEW + timedelta(seconds=index)
            response = board(t, [quote(t)])
            response["games"][0].update(updates)
            capture.record(self.db, DAY, response)
            self.assertEqual(self.game(t)["reason"], expected)
        self.save(REVIEW + timedelta(minutes=1))
        self.assertEqual(self.game(REVIEW + timedelta(minutes=1))["reason"], "empty_board")
        self.assertEqual(capture.coverage(self.db, DAY, TIP)["counts"]["due"], 2)

    def test_worker_restart_deduplicates_changes_and_protects_review(self):
        t = REVIEW - timedelta(seconds=100)
        self.save(t, [quote(t)])
        self.assertEqual([x["kind"] for x in worker.notices(self.db, DAY, t)], ["display"])
        self.assertEqual(worker.notices(self.db, DAY, t), [])
        t += timedelta(seconds=10)
        self.save(t, [quote(t, home_odds=-125)])
        self.assertEqual(worker.notices(self.db, DAY, t)[0]["kind"], "update")
        self.save(REVIEW, error="provider_failure")
        updates = worker.notices(self.db, DAY, REVIEW)
        self.assertEqual([x["kind"] for x in updates], ["withdrawal", "review", "review"])
        self.assertEqual(updates[1]["offer"]["reason"], "provider_failure")
        self.assertEqual(worker.notices(self.db, DAY, REVIEW), [])

    def test_no_retroactive_observation_or_old_alert_after_restart(self):
        t = REVIEW + timedelta(minutes=2)
        self.save(t, [quote(t)])
        self.assertEqual(self.game()["reason"], "no_observation")
        self.assertFalse(any(n["kind"] == "review" for n in worker.notices(self.db, DAY, t)))
        self.assertEqual(capture.coverage(self.db, DAY, t)["counts"]["three_books"], 0)

    def test_ledger_preserves_regional_key_and_deduplicates_case(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "paper.sqlite"
            game = dict(home="NYK", away="MIA", observed=stamp(REVIEW), tip=stamp(TIP), model="m",
                        home_odds=-120, away_odds=110, home_probability=.55, total=None,
                        over_probability=None, paper_side="pass")
            with patch.object(paper, "datetime", wraps=datetime) as mock:
                mock.now.return_value = REVIEW
                self.assertEqual(paper.record([dict(game, book="DraftKings")], path), 1)
                with closing(sqlite3.connect(path)) as con, con:
                    con.execute("UPDATE paper SET book='DraftKings'")
                rows = [dict(game, book=b) for b in ("draftkings", "draftkings_ny", "DraftKings_NY")]
                self.assertEqual(paper.record(rows, path), 1)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "test.sqlite"
        self.enterContext(patch.object(capture, "fixtures", return_value=SLATE))
        self.enterContext(patch.dict(os.environ, PROPLINE_API_KEY="fixture-key"))
        self.t = REVIEW - timedelta(seconds=55)

    def tick(self, fetch):
        with closing(capture.connect(self.path)) as db:
            return worker.tick(db, ["propline"], fetch=fetch, clock=lambda: self.t)

    def test_shared_tip_and_restart_cost_one_poll_and_never_print_a_key(self):
        fetch = Mock(return_value=board(self.t, [quote(self.t)], [quote(self.t)]))
        first = self.tick(fetch)
        self.assertEqual(first["polls"][0]["purpose"], "t30")
        self.assertEqual(first["polls"][0]["usage"]["credits"], 1)
        self.assertNotIn("fixture-key", json.dumps(first))
        self.assertEqual(self.tick(fetch)["polls"], [])
        fetch.assert_called_once()
        self.assertEqual(len(capture.local_board(DAY, self.t, self.path)["games"]), 2)

    def test_exhausted_quota_is_a_visible_gap_with_no_fallback(self):
        fetch = Mock(side_effect=free_feeds.FeedError("secret", http_status=429))
        first = self.tick(fetch)
        self.assertEqual(first["polls"][0]["usage"]["remaining"], 0)
        self.t += timedelta(minutes=1)
        result = self.tick(fetch)
        self.assertEqual(result["polls"][0]["error"], "quota_gap")
        self.assertEqual(result["notices"][0]["kind"], "review")
        fetch.assert_called_once()
        self.assertEqual(capture.local_board(DAY, self.t, self.path)["games"][0]["reason"], "quota_gap")

    def test_daily_quota_cannot_be_overridden_by_an_unrelated_monthly_header(self):
        headers = {"x-daily-limit": "1000", "x-daily-remaining": "0", "x-requests-remaining": "499"}
        fetch = Mock(return_value=board(self.t, [quote(self.t)], headers=headers))
        self.assertEqual(self.tick(fetch)["polls"][0]["usage"]["remaining"], 0)
        self.t += timedelta(minutes=1)
        self.assertEqual(self.tick(fetch)["polls"][0]["error"], "quota_gap")
        fetch.assert_called_once()

    def test_unverified_zero_charge_does_not_refund_a_failed_request(self):
        with closing(capture.connect(self.path)) as db:
            free_budget.initialize(db)
            rid = free_budget.reserve(db, "the_odds_api", self.t)
            worker._settle(db, rid, dict(provider="the_odds_api", http_status=503,
                                         headers={"x-requests-last": "0"}))
            self.assertEqual(free_budget.usage(db, "the_odds_api", self.t)["credits"], 1)
            rid = free_budget.reserve(db, "the_odds_api", self.t)
            headers = {"x-requests-last": "0", "x-requests-used": "1", "x-requests-remaining": "499"}
            worker._settle(db, rid, dict(provider="the_odds_api", http_status=200, headers=headers))
            self.assertEqual(free_budget.usage(db, "the_odds_api", self.t)["credits"], 1)

    def test_read_only_and_missing_key_never_use_network(self):
        self.assertEqual(len(capture.local_board(DAY, self.t, self.path)["games"]), 2)
        self.assertFalse(self.path.exists())
        fetch = Mock()
        with patch.dict(os.environ, PROPLINE_API_KEY=""):
            result = self.tick(fetch)
        fetch.assert_not_called()
        self.assertEqual(result["polls"][0]["error"], "missing_key_or_permission")
        self.assertEqual(result["polls"][0]["usage"]["credits"], 0)

    def test_unverified_free_tier_blocks_future_attempts_across_restarts(self):
        fetch = Mock(side_effect=free_feeds.FeedError("unsafe provider message", http_status=200, stop=True))
        for _ in range(2):
            result = self.tick(fetch)
            self.assertEqual(result["polls"][0]["error"], "provider_blocked")
            self.assertEqual(result["polls"][0]["usage"]["credits"], 1)
            self.assertNotIn("unsafe provider message", json.dumps(result))
            self.t += timedelta(minutes=1)
        fetch.assert_called_once()

    def test_worker_reports_the_persisted_cache_and_empty_errors(self):
        for reason, kwargs in [("cached_response", {"headers": {"age": "1"}}), ("empty_board", {})]:
            data = board(self.t, **kwargs)
            result = self.tick(Mock(return_value=data))
            self.assertEqual(result["polls"][0]["error"], reason)
            self.t += timedelta(minutes=1)
        self.assertEqual(worker._counter({"credits": "450.0"}, "credits"), 450)

    def test_slow_response_does_not_spend_next_providers_expired_slot(self):
        self.t = REVIEW - timedelta(seconds=1)

        def slow(*args, **kwargs):
            self.t += timedelta(seconds=2)
            return board(self.t, [quote(self.t)])

        with closing(capture.connect(self.path)) as db:
            result = worker.tick(db, ["propline", "the_odds_api"], fetch=slow, clock=lambda: self.t)
            self.assertEqual([p["provider"] for p in result["polls"]], ["propline"])
            self.assertEqual(capture.replay(db, DAY, REVIEW)["games"][0]["reason"], "no_observation")
