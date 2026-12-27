"""Offline rehearsal of every review and close on a bundled twelve-game slate."""
from collections import Counter
from contextlib import closing
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.markets import free_budget, free_feeds, ny_capture, ny_worker
from src.markets.normalize import stamp, utc


DAY = date(2026, 12, 27)
BOOKS = ("draftkings", "fanduel", "betrivers")
MINUTE = timedelta(minutes=1)


def synthetic_board(slate, now):
    """Feed real adapter parsing only synthetic national prices. No scores or keys."""
    seen = stamp(now - timedelta(seconds=1))
    events = []
    for fixture in slate:
        if utc(fixture["tip"]) <= now:
            continue
        outcomes = [dict(name=fixture[side], side=side, price=price, last_seen_at=seen)
                    for side, price in (("home", -120), ("away", 110))]
        market = dict(key="h2h", outcomes=outcomes, suspended_at=None, last_update=seen)
        books = [dict(key=key, markets=[market], last_update=seen) for key in BOOKS]
        events.append(dict(id=fixture["event"], home_team=fixture["home"], away_team=fixture["away"],
                           sport_key="basketball_nba", commence_time=fixture["tip"], live=False,
                           bookmakers=books))
    payload = json.dumps(events, sort_keys=True).encode()
    return dict(provider="propline", requested_at=stamp(now), received_at=stamp(now), http_status=200,
                headers={"x-daily-limit": "1000"}, bytes_received=len(payload), sha256=sha256(payload).hexdigest(),
                games=free_feeds.parse("propline", events))


class FullSlateRehearsal(unittest.TestCase):
    def test_fourteen_slates_keep_days_without_any_collection(self):
        start = date(2026, 12, 26)
        report = ny_capture.window(None, start, utc("2026-12-27T06:00:00Z"))
        self.assertEqual(len(report["slates"]), 14)
        self.assertEqual(report["slates"][-1]["day"], "2027-01-08")
        self.assertEqual(report["counts"]["scheduled"], 112)
        self.assertEqual(report["counts"]["due"], 8)
        self.assertEqual(report["required"], 90)
        self.assertIsNone(report["target_met"])
        complete = ny_capture.window(None, start, utc("2027-01-10T05:00:00Z"))
        self.assertEqual(complete["counts"]["due"], 112)
        self.assertFalse(complete["target_met"])

    def test_december_27_every_cutoff_outage_restart_and_utc_rollover(self):
        slate = ny_capture.fixtures(DAY)
        tips = Counter(utc(game["tip"]) for game in slate)
        self.assertEqual(len(slate), 12)
        self.assertEqual([tips[t] for t in sorted(tips)], [1, 5, 2, 1, 1, 2])
        outage_tip = utc("2026-12-28T00:00:00+00:00")
        outage = outage_tip - 31 * MINUTE
        missed = {g["event"] for g in slate if utc(g["tip"]) == outage_tip}
        self.assertEqual(len(missed), 2)

        # Simulate a worker online only for these windows. Issue one more
        # board just before the outage. It must not carry through the failure.
        windows = {t - lead * MINUTE for t in tips for lead in (31, 30, 3, 2)}
        windows.add(outage - MINUTE)
        calls, purposes, reviews = [], Counter(), []

        def fetch(provider, *, reservation, opt_in, clock):
            self.assertEqual(provider, "propline")
            self.assertTrue(opt_in)
            self.assertGreater(reservation, 0)
            now = clock()
            calls.append(now)
            if now == outage + timedelta(seconds=5):
                raise free_feeds.FeedError("synthetic outage", http_status=503)
            return synthetic_board(slate, now)

        fake = SimpleNamespace(environ={"PROPLINE_API_KEY": "offline-fixture"})
        with TemporaryDirectory() as tmp, patch.object(ny_worker, "os", fake):
            path = Path(tmp) / "rehearsal.sqlite"
            for window in sorted(windows):
                now = window + timedelta(seconds=5)
                # Close and reopen even when two cutoffs share a UTC day.
                with closing(ny_capture.connect(path)) as db:
                    tick = ny_worker.tick(db, ["propline"], fetch=fetch, clock=lambda: now)
                self.assertEqual(tick["real_money"], "PASS")
                poll, = tick["polls"]
                purposes[poll["purpose"]] += 1
                self.assertEqual(poll["error"], "provider_failure" if window == outage else None)
                for notice in tick["notices"]:
                    self.assertEqual(notice["decision"], "PASS")
                    if notice["kind"] == "review":
                        reviews.append(notice)
                if window == outage:
                    with closing(ny_capture.connect(path)) as restarted:
                        again = ny_worker.tick(restarted, ["propline"], fetch=fetch,
                                               clock=lambda: now + timedelta(seconds=3))
                    self.assertEqual((again["polls"], again["notices"]), ([], []))

            self.assertEqual((len(calls), len(set(calls))), (25, 25))
            self.assertEqual(purposes, {"t30": 6, "t2": 6, "board": 13})
            self.assertCountEqual([r["event"] for r in reviews], [g["event"] for g in slate])
            self.assertFalse(any(r["missed"] for r in reviews))
            self.assertEqual({r["event"] for r in reviews if r["offer"]["reason"] == "provider_failure"},
                             missed)
            with closing(ny_capture.connect(path)) as db:
                self.assertEqual(free_budget.usage(db, "propline", outage)["requests"], 13)
                self.assertEqual(free_budget.usage(db, "propline", outage_tip)["requests"], 12)
                # Even after recovery, an earlier report sees only receipts at its cutoff.
                cutoff = outage_tip - 30 * MINUTE
                frozen = ny_capture.coverage(db, DAY, cutoff)
                self.assertEqual(frozen["counts"]["due"], 8)
                self.assertEqual(frozen["counts"]["three_books"], 6)
                self.assertIsNone(frozen["target_met"])
                recovered = ny_capture.replay(db, DAY, cutoff + timedelta(seconds=5))
                for game in recovered["games"]:
                    if game["event"] in missed:
                        self.assertEqual(game["reason"], "us_reference")
                        self.assertEqual(game["decision"], "PASS")
                full = ny_capture.coverage(db, DAY, max(tips))
            self.assertEqual(full["real_money"], "PASS")
            self.assertEqual(full["counts"]["scheduled"], 12)
            self.assertEqual(full["counts"]["due"], 12)
            self.assertEqual(full["counts"]["three_books"], 10)
            self.assertTrue(full["target_met"])
            self.assertEqual(full["books"], {book: 10 for book in BOOKS})
            for key in ("draftkings_ny", "target_plus_three", "rechecked", "benchmark"):
                self.assertEqual(full["counts"][key], 0)
            self.assertEqual(full["providers"]["propline"]["successful"], 24)
            self.assertEqual(full["providers"]["propline"]["provider_failure"], 1)
