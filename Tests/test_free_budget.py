"""Free quota accounting, using only local fixtures and the bundled schedule."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from src.markets import free_budget as budget


UTC = timezone.utc
START = datetime(2027, 1, 1, tzinfo=UTC)
PROP = "propline"
ODDS = "the_odds_api"


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        budget.initialize(self.db)

    def test_january_2027_counts_boards_by_billing_time(self):
        result = budget.replay()
        self.assertEqual((result["games"], result["distinct_tips"]), (236, 162))
        cases = [("every_minute", 23760, 840, 0), ("mixed", 12576, 600, 0), ("near_30s", 22356, 1170, 3)]
        for mode, total, peak, days in cases:
            row = result[PROP][mode]
            self.assertEqual((row["requests"], row["peak"], row["over_limit_days"]), (total, peak, days))
            self.assertEqual(row["peak_reserved_bytes"], peak * budget.MAX_BYTES)
        self.assertEqual(result[ODDS], dict(t30=162, t2=162, daytime=62, recheck=60, scores=32,
                                          retries=22, shortfall=0))
        self.assertEqual(budget.protected(self.db, ODDS, START), 416)

    def test_restart_retains_outstanding_reservation_and_blocks_another_worker(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fresh.sqlite"
            with closing(sqlite3.connect(path)) as db:
                budget.initialize(db)
                first = budget.reserve(db, PROP, START)
                budget.reconcile(db, first, size=1, remaining=1)
                budget.reserve(db, PROP, START)  # process ends before receiving a response
            with closing(sqlite3.connect(path)) as restarted:
                budget.initialize(restarted)
                usage = budget.usage(restarted, PROP, START)
                self.assertEqual((usage["remaining"], usage["pending"], usage["bytes"]),
                                 (0, 1, budget.MAX_BYTES + 1))
                with self.assertRaises(budget.BudgetError):
                    budget.reserve(restarted, PROP, START, purpose="retry")

    def test_free_caps_without_any_provider_headers(self):
        for provider, limit in ((PROP, 1000), (ODDS, 500)):
            for i in range(limit):
                budget.reserve(self.db, provider, START + timedelta(minutes=i), max_bytes=1)
            with self.assertRaisesRegex(budget.BudgetError, "quota"):
                budget.reserve(self.db, provider, START + timedelta(minutes=limit), max_bytes=1)
            self.assertEqual(budget.usage(self.db, provider, START)["requests"], limit)

    def test_byte_reservation_releases_only_known_unused_wire_bytes(self):
        maximum = budget.DAILY_BYTES
        rid = budget.reserve(self.db, PROP, START, max_bytes=maximum)
        with self.assertRaisesRegex(budget.BudgetError, "bandwidth"):
            budget.reserve(self.db, PROP, START, max_bytes=1)
        budget.reconcile(self.db, rid, size=maximum - 20)
        last = budget.reserve(self.db, PROP, START, max_bytes=20)
        budget.reconcile(self.db, last, size=None)
        self.assertEqual(budget.usage(self.db, PROP, START)["bytes"], maximum)
        with self.assertRaisesRegex(budget.BudgetError, "bandwidth"):
            budget.reserve(self.db, PROP, START, max_bytes=1)

    def test_outage_and_free_empty_odds_response(self):
        lost = budget.reserve(self.db, ODDS, START)
        budget.reconcile(self.db, lost, size=None)
        empty = budget.reserve(self.db, ODDS, START, purpose="retry")
        budget.reconcile(self.db, empty, size=2, credits=0, remaining=499)
        used = budget.usage(self.db, ODDS, START)
        self.assertEqual((used["requests"], used["credits"], used["remaining"]), (2, 1, 499))
        with self.assertRaisesRegex(budget.BudgetError, "settled"):
            budget.reconcile(self.db, empty, size=0, credits=0)

    def test_daily_and_monthly_boundaries_are_utc_even_for_late_responses(self):
        # Jan 31 at 19:00 EST is midnight Feb 1 UTC.
        next_month = datetime.fromisoformat("2027-01-31T19:00:00-05:00")
        before = next_month - timedelta(microseconds=1)
        rid = budget.reserve(self.db, ODDS, before)
        budget.reserve(self.db, ODDS, next_month)
        budget.reconcile(self.db, rid, size=100, remaining=0)
        self.assertEqual(budget.usage(self.db, ODDS, before)["remaining"], 0)
        self.assertEqual(budget.usage(self.db, ODDS, next_month)["remaining"], 499)
        today = budget.reserve(self.db, PROP, next_month)
        budget.reconcile(self.db, today, size=100, remaining=0)
        tomorrow = next_month + timedelta(days=1)
        self.assertEqual(budget.usage(self.db, PROP, tomorrow)["remaining"], 1000)
        self.assertEqual(budget.usage(self.db, ODDS, tomorrow)["remaining"], 499)

    def test_late_or_paid_tier_headers_cannot_increase_the_free_limit(self):
        first = budget.reserve(self.db, ODDS, START)
        second = budget.reserve(self.db, ODDS, START)
        budget.reconcile(self.db, second, size=9, remaining=2)
        budget.reconcile(self.db, first, size=9, remaining=50000)
        self.assertEqual(budget.usage(self.db, ODDS, START)["remaining"], 1)
        last = budget.reserve(self.db, ODDS, START)
        budget.reconcile(self.db, last, size=9, remaining=50000)
        with self.assertRaises(budget.BudgetError):
            budget.reserve(self.db, ODDS, START)

    def test_unexpected_debits_persist_and_stop_only_affected_provider(self):
        rid = budget.reserve(self.db, PROP, START, max_bytes=10)
        with self.assertRaisesRegex(budget.BudgetError, "suspended"):
            budget.reconcile(self.db, rid, size=11)
        self.assertEqual(budget.usage(self.db, PROP, START)["bytes"], 11)
        with self.assertRaises(budget.BudgetError):
            budget.reserve(self.db, PROP, START)
        rid = budget.reserve(self.db, ODDS, START)
        with self.assertRaisesRegex(budget.BudgetError, "suspended"):
            budget.reconcile(self.db, rid, size=10, credits=2)
        self.assertEqual(budget.usage(self.db, ODDS, START)["credits"], 2)
        self.assertEqual(budget.usage(self.db, ODDS, START)["remaining"], 0)

    def test_delayed_tips_and_shared_boards_recompute_holds(self):
        prior = START + timedelta(minutes=15)
        later = START + timedelta(minutes=30)
        self.assertEqual(budget.protected(self.db, ODDS, START, [prior]), 93)
        self.assertEqual(budget.protected(self.db, ODDS, START, [later, later]), 94)
        self.assertEqual(budget.protected(self.db, ODDS, START, [prior, later]), 95)
        moved = START + timedelta(days=1, minutes=15)
        # Only T-30 is due before PropLine's daily reset.
        self.assertEqual(budget.protected(self.db, PROP, START, [moved]), 61)
        self.assertEqual(budget.protected(self.db, ODDS, START, [moved]), 94)

    def test_worker_poll_lead_assigns_both_slots_to_the_actual_utc_period(self):
        rollover = datetime(2027, 2, 1, tzinfo=UTC)
        tips = [rollover + timedelta(minutes=lead) for lead in (2, 30)]
        now = rollover - timedelta(seconds=45)
        for provider, reserve in ((PROP, 60), (ODDS, 92)):
            self.assertEqual(budget.protected(self.db, provider, now, tips), reserve)
            self.assertEqual(budget.protected(self.db, provider, now, tips, lead_minutes=1), reserve + 2)
            self.assertEqual(budget.protected(self.db, provider, rollover, tips, lead_minutes=1), reserve + 1)
            self.assertEqual(budget.protected(self.db, provider, now, tips, lead_minutes=1, purpose="t2"),
                             reserve + 1)

    def test_hold_blocks_low_priority_and_honors_t30_score_and_recheck(self):
        tips = [START + timedelta(minutes=30)]
        rid = budget.reserve(self.db, ODDS, START)
        budget.reconcile(self.db, rid, size=2, remaining=93)

        def poll(purpose, credits=1):
            hold = budget.protected(self.db, ODDS, START, tips, purpose=purpose)
            rid = budget.reserve(self.db, ODDS, START, purpose=purpose, credits=credits, hold=hold)
            budget.reconcile(self.db, rid, size=1)

        with self.assertRaises(budget.BudgetError):
            poll("retry")
        poll("t30")
        later = START + timedelta(minutes=31)
        for purpose, credits in (("recheck", 1), ("score", 2)):
            hold = budget.protected(self.db, ODDS, later, tips, purpose=purpose)
            budget.reserve(self.db, ODDS, later, purpose=purpose, credits=credits, hold=hold)
        self.assertEqual(budget.protected(self.db, ODDS, later, tips), 89)
        self.assertEqual(budget.usage(self.db, ODDS, later)["remaining"], 89)

    def test_bad_inputs_and_external_transactions_fail_closed(self):
        for provider, tick, kwargs in [
                ("paid", START, {}), (PROP, START.replace(tzinfo=None), {}), (PROP, START, dict(hold=-1)),
                (ODDS, START, dict(credits=0)), (ODDS, START, dict(purpose="score")),
                (PROP, START, dict(max_bytes=0)), (PROP, START, dict(purpose="unrecognized"))]:
            with self.subTest(provider=provider, kwargs=kwargs), self.assertRaises(budget.BudgetError):
                budget.reserve(self.db, provider, tick, **kwargs)
        self.db.execute("BEGIN")
        with self.assertRaisesRegex(budget.BudgetError, "independent"):
            budget.reserve(self.db, ODDS, START)
        self.assertTrue(self.db.in_transaction)
        self.db.rollback()
        self.assertEqual(budget.usage(self.db, ODDS, START)["requests"], 0)
