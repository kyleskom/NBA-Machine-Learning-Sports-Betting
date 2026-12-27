import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from src.markets import WINDOWS, collect, connect, coverage, ingest, pilot, replay, schedule


class TestMarkets(unittest.TestCase):
    def setUp(self):
        self.con = connect(":memory:")
        self.addCleanup(self.con.close)
        self.day = date(2026, 12, 25)
        self.tip = datetime(2026, 12, 26, 1, tzinfo=timezone.utc)
        self.now = self.tip - timedelta(minutes=30)
        self.fixture = dict(home_team="MIN", away_team="OKC", match_id="433", date=self.tip.isoformat())
        self.game = dict(self.fixture, status="scheduled", home_ml={"a": -120, "b": -125, "c": -123},
                         away_ml={"a": 105, "b": 110, "c": 107},
                         home_spread={"a": -2.5}, away_spread={"a": 2.5},
                         home_spread_odds={"a": -110}, away_spread_odds={"a": -110},
                         total={"b": 223}, over_odds={"b": -115}, under_odds={"b": -105})

    def capture(self, when, **changes):
        return ingest(self.con, self.day, [dict(self.game, **changes)], when, scheduled=[self.fixture])

    def view(self, at):
        return replay(self.con, self.day, at)[0]

    def test_one_response_all_books_and_raw_evidence(self):
        with patch("src.DataProviders.SbrOddsProvider.scoreboard", return_value=[self.game]) as fetch:
            result = collect(self.con, self.day)
        fetch.assert_called_once_with(self.day)
        self.assertEqual(result["sides"], 10)
        self.assertEqual(result["games"], len(schedule(self.day)))
        raw, parser = self.con.execute("SELECT raw_json, parser_version FROM requests").fetchone()
        self.assertIn("away_spread_odds", raw)
        self.assertTrue(parser)

    def test_idempotent_receipt_changed_price_and_replay(self):
        receipt = self.capture(self.now)
        self.assertEqual(receipt, self.capture(self.now))
        earlier = self.view(self.now)
        self.assertEqual(earlier["home"], "Minnesota Timberwolves")
        self.assertEqual(earlier["away"], "Oklahoma City Thunder")
        self.assertEqual(len(earlier["quotes"]), 5)
        self.assertTrue(all(q["provider_time"] is None for q in earlier["quotes"]))
        self.assertEqual(earlier["quotes"][1]["line"], -2.5)
        self.assertEqual(earlier["quotes"][3]["under_odds"], -105)
        when = self.now + timedelta(seconds=1)
        self.capture(when, home_ml={"a": -115})
        self.assertEqual(self.view(when)["quotes"][0]["home_odds"], -115)
        self.assertEqual(self.view(self.now), earlier)
        with self.assertRaises(ValueError):
            self.capture(when, status="suspended")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 2)

    def test_newest_response_only_and_both_clocks(self):
        self.capture(self.now)
        later = self.now + timedelta(seconds=10)
        self.capture(later, market_status={"moneyline": {"a": "suspended"}},
                     provider_time={"b": (later - timedelta(minutes=6)).isoformat(),
                                    "c": (later + timedelta(seconds=1)).isoformat()})
        self.assertEqual(self.view(later)["reason"], "no_moneyline")
        self.assertEqual([q["market"] for q in self.view(later)["quotes"]], ["spread"])
        self.capture(later + timedelta(seconds=1), status="suspended")
        self.assertFalse(self.view(later + timedelta(seconds=1))["quotes"])
        self.capture(later + timedelta(seconds=2), away_ml={}, away_spread={"a": 2}, total={})
        self.assertFalse(self.view(later + timedelta(seconds=2))["quotes"])
        self.assertEqual(self.view(self.now + timedelta(minutes=6))["reason"], "stale")
        self.assertFalse(replay(self.con, self.day, self.tip, 3600)[0]["quotes"])
        with self.assertRaises(ValueError):
            self.view(self.now.replace(tzinfo=None))

    def test_empty_failed_and_missing_slate_are_distinct(self):
        with patch("src.DataProviders.SbrOddsProvider.scoreboard", side_effect=RuntimeError):
            self.assertEqual(collect(self.con, self.day)["outcome"], "provider_failure")
        other = date(2026, 10, 1)
        result = ingest(self.con, other, [], self.now, scheduled=[])
        self.assertEqual(result["outcome"], "empty_slate")
        another = ingest(self.con, other, [], self.now + timedelta(seconds=1), scheduled=[self.fixture])
        self.assertEqual(another["outcome"], "empty_unverified")

    def test_failed_or_removed_game_invalidates_previously_valid_pairs(self):
        self.capture(self.now)
        for offset, failed, reason in [(1, True, "provider_failure"), (2, False, "missing")]:
            when = self.now + timedelta(seconds=offset)
            ingest(self.con, self.day, [], when, scheduled=[], failed=failed)
            self.assertEqual(self.view(when)["reason"], reason)
            self.assertFalse(self.view(when)["quotes"])

    def test_rescheduled_game_keeps_id_and_does_not_rewrite_old_cutoff(self):
        self.capture(self.now, game_id="g1")
        previous = self.view(self.now)
        later = self.now + timedelta(minutes=1)
        self.capture(later, game_id="g1", status="postponed")
        self.assertEqual(self.view(later)["reason"], "postponed")
        day = self.day + timedelta(days=1)
        moved = dict(self.game, game_id="g1", date=(self.tip + timedelta(days=1)).isoformat())
        new = later + timedelta(minutes=1)
        ingest(self.con, day, [moved], new, scheduled=[])
        self.assertEqual(replay(self.con, day, new)[0]["game_id"], previous["game_id"])
        self.assertEqual(replay(self.con, self.day, new), [])
        self.assertEqual(self.view(self.now), previous)
        self.assertEqual(self.con.execute("SELECT previous_request FROM events WHERE request_id=3").fetchone()[0], 2)

    def test_coverage_uses_real_cutoffs_including_unquoted_games(self):
        second = dict(self.fixture, home_team="BOS", away_team="NYK", match_id="434")
        for minutes in WINDOWS:
            ingest(self.con, self.day, [self.game], self.tip - timedelta(minutes=minutes),
                   scheduled=[self.fixture, second])
        final = self.tip + timedelta(hours=3)
        self.capture(final, home_score=101, away_score=98, status="Final OT")
        report = coverage(self.con, self.day, final)
        self.assertEqual(report["scheduled_games"], 2)
        self.assertEqual(report["finals"], 1)
        self.assertEqual(report["complete_games"], 1)
        self.assertEqual(report["three_books_fraction_30m"], .5)
        self.assertEqual(report["windows"]["30"]["spread"], 1)
        self.assertEqual(report["distinct_moneyline_books"], ["a", "b", "c"])
        self.assertEqual(coverage(self.con, self.day, self.now)["windows"]["10"]["due"], 0)

    def test_invalid_and_non_executable_books_retained_only_as_evidence(self):
        self.capture(self.now, home_ml={"consensus": -120, "unknown_10": -120, "c": -300},
                     away_ml={"consensus": 110, "unknown_10": 110, "c": -300})
        self.assertEqual(self.view(self.now)["reason"], "no_moneyline")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM quotes").fetchone()[0], 10)

    def test_known_pregame_status_only_and_ambiguous_book_names(self):
        self.capture(self.now, status="8:00 PM ET", home_ml={"FanDuel": -115}, away_ml={"FanDuel": 105})
        self.assertEqual(self.view(self.now)["quotes"][-1]["book"], "fanduel")
        for n, changes in enumerate([
            dict(status=""), dict(status="Q1"), dict(status="8:01 1st"), dict(home_score=1),
            dict(home_ml={"A": -115, " a ": -110}, away_ml={"A": 105, " a ": 100}),
        ], 1):
            when = self.now + timedelta(seconds=n)
            self.capture(when, **changes)
            self.assertTrue(self.view(when)["reason"])

    def test_book_alias_cannot_bypass_a_suspension_or_a_stale_clock(self):
        self.capture(self.now, market_status={"moneyline": {" A ": "suspended"}},
                     provider_time={"B": (self.now - timedelta(minutes=6)).isoformat(),
                                    "c": self.now.isoformat(), "C": self.now.isoformat()})
        self.assertEqual(self.view(self.now)["reason"], "no_moneyline")

    def test_start_cannot_be_undone_by_a_later_scheduled_payload(self):
        self.capture(self.now)
        self.capture(self.now + timedelta(seconds=1), home_score=2)
        later = self.now + timedelta(seconds=2)
        self.capture(later)
        self.assertEqual(self.view(later)["reason"], "started")
        self.assertFalse(self.view(later)["quotes"])
        self.assertTrue(self.view(self.now)["quotes"])

    def test_scoreless_live_game_stays_closed_after_a_tip_correction(self):
        when = self.tip + timedelta(seconds=1)
        receipt = self.capture(when, status="1st 11:55", home_score=0, away_score=0)
        self.assertEqual(self.view(when)["status"], "started")
        later = when + timedelta(seconds=1)
        self.capture(later, date=(self.tip + timedelta(minutes=5)).isoformat())
        # Earlier parser versions stored the provider's raw status verbatim.
        for status in ("in-progress", "live", "q1", "1st 11:55", "8:01 1st", "halftime"):
            with self.subTest(status=status):
                self.con.execute("UPDATE events SET status=? WHERE request_id=?", (status, receipt["id"]))
                self.assertEqual(self.view(later)["reason"], "started")
                self.assertFalse(self.view(later)["quotes"])

    def test_premature_or_implausible_final_cannot_grade_a_forecast(self):
        self.capture(self.now, status="Final", home_score=105, away_score=95)
        self.assertEqual(self.view(self.tip)["reason"], "invalid_final")
        later = self.tip + timedelta(hours=3)
        self.capture(later, status="Final", home_score=2, away_score=1)
        self.assertEqual(self.view(later)["reason"], "invalid_final")
        self.capture(later + timedelta(seconds=1), status="Final", home_score=100, away_score=110)
        self.assertEqual(self.view(later + timedelta(seconds=1))["away_score"], 110)

    def test_final_survives_newer_missing_or_pregame_snapshot(self):
        final = self.tip + timedelta(hours=3)
        self.capture(final, status="Final", home_score=111, away_score=100)
        self.capture(final + timedelta(seconds=1), status="scheduled")
        later = final + timedelta(seconds=2)
        ingest(self.con, self.day, [], later, scheduled=[self.fixture])
        self.assertEqual(self.view(later)["home_score"], 111)
        self.assertEqual(self.view(later)["reason"], "final")

    def test_pilot_does_not_drop_missed_calendar_days(self):
        self.capture(self.now)
        calendar = {self.day - timedelta(days=n): [self.fixture] for n in range(14)}
        with patch("src.markets.replay.calendar", return_value=calendar):
            report = pilot(self.con, self.day, self.tip)
        self.assertEqual(report["missing_slates"], 13)
        self.assertEqual(report["scheduled_games"], 14)
        self.assertEqual(report["three_books_fraction_30m"], 1 / 14)
        self.assertFalse(report["target_met"])
        self.assertEqual(report["shortfall_games"], 11)

    def test_match_number_links_move_when_provider_id_unavailable(self):
        self.capture(self.now)
        earlier = self.view(self.now)
        day = self.day + timedelta(days=1)
        new = self.now + timedelta(seconds=1)
        moved = (self.tip + timedelta(days=1)).isoformat()
        ingest(self.con, day, [dict(self.game, date=moved)], new, scheduled=[dict(self.fixture, date=moved)])
        later = new + timedelta(seconds=1)
        ingest(self.con, self.day, [], later, scheduled=[self.fixture])
        self.assertEqual(replay(self.con, self.day, later), [])
        self.assertEqual(replay(self.con, day, later)[0]["game_id"], earlier["game_id"])
