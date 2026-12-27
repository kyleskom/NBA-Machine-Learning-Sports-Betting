"""Replay price and report revisions with independent decision and evaluation clocks."""
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.Players import store
from src.Players.reports import import_report
from src.Utils.Expected_Value import edge, no_vig
from src.markets import connect, ingest
from src.markets.intelligence import COLUMNS, build_intelligence, closing_value, clv


class IntelligenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.markets = Path(temp.name) / "markets.sqlite"
        self.players = Path(temp.name) / "players.sqlite"
        self.con = connect(self.markets)
        self.addCleanup(self.con.close)
        self.player_con = store.connect(self.players)
        self.addCleanup(self.player_con.close)
        self.day = date(2026, 12, 25)
        self.now = datetime.fromisoformat("2026-12-25T18:00:00-05:00")
        self.tip = self.now + timedelta(hours=1)
        self.game = dict(home_team="MIN", away_team="OKC", date=self.tip.isoformat(),
                         status="scheduled", home_ml={"a": -120, "b": -115, "c": -135},
                         away_ml={"a": 105, "b": 100, "c": 110})
        self.rows = pd.DataFrame([dict(Date=str(self.day), Home="MIN", Away="OKC",
                                       ML_Home=-120, ML_Away=105, cutoff=self.now, tip=self.tip)], index=[3])

    def save(self, minutes, **changes):
        ingest(self.con, self.day, [dict(self.game, **changes)], self.now + timedelta(minutes=minutes),
               scheduled=[self.game])

    def report(self, minutes, status, lag=0, team="MIN"):
        published = self.now + timedelta(minutes=minutes)
        payload = dict(game_date=str(self.day), published_at=published,
                       records=[dict(team=team, player_name="Joe Test", status=status)],
                       _artifact=dict(content=status.encode(), source_url="fixture", parser_version="v1"))
        import_report(self.player_con, payload, "injuries", "fixture", published + timedelta(minutes=lag))

    def features(self):
        return build_intelligence(self.rows, self.markets, self.players).loc[3]

    def test_market_features_and_post_decision_isolation(self):
        self.save(-20, home_ml={"a": -110}, away_ml={"a": 100})
        self.save(-10, home_ml={"a": -140}, away_ml={"a": 115})
        self.save(-1)
        x = self.features()
        p, old, first = no_vig(-120, 105), no_vig(-140, 115), no_vig(-110, 100)
        self.assertEqual(list(x.index), COLUMNS)
        self.assertEqual(x.consensus_books, 3)
        self.assertAlmostEqual(x.consensus_fair_probability, p)
        self.assertAlmostEqual(x.sportsbook_disagreement, no_vig(-135, 110) - no_vig(-115, 100))
        self.assertGreater(x.cross_book_dispersion, 0)
        self.assertEqual(x.quote_age_seconds, 60)
        self.assertEqual(x.velocity_books, 1)
        self.assertAlmostEqual(x.line_movement_velocity, (p - old) * 60 / 9)
        self.assertEqual(x.volatility_books, 1)
        self.assertAlmostEqual(x.market_volatility, abs((old - first) - (p - old)) / 2)
        self.save(58)
        self.assertFalse(set(closing_value(self.rows, self.markets)) & set(COLUMNS))
        pd.testing.assert_series_equal(x, self.features())

    def test_reaction_requires_real_revision_and_receipt_bracket(self):
        self.save(-10, home_ml={"a": -140}, away_ml={"a": 115})
        self.save(-1)
        self.report(-30, "questionable")
        self.report(-5, "out", lag=6)
        self.assertEqual(self.features().reaction_books, 0)
        self.report(-4, "out", lag=2)
        x = self.features()
        self.assertEqual(x.reaction_books, 1)
        self.assertAlmostEqual(x.injury_price_reaction, no_vig(-120, 105) - no_vig(-140, 115))
        self.report(0, "active")
        self.assertEqual(self.features().reaction_books, 0)

    def test_clock_and_schedule_changes(self):
        self.save(-60, date=(self.tip + timedelta(minutes=10)).isoformat())
        self.save(-4, provider_time=(self.now - timedelta(minutes=4)).isoformat())
        self.save(-1, provider_time=(self.now - timedelta(minutes=4)).isoformat())
        x = self.features()
        self.assertEqual(x.velocity_books, 0)
        self.assertEqual(x.quote_age_seconds, 240)
        self.rows["cutoff"] = self.now + timedelta(minutes=2)
        self.assertFalse(self.features().any())

    def test_close_requires_decision_match_and_later_three_book_snapshot(self):
        self.save(0)
        self.save(50)
        self.assertTrue(closing_value(self.rows, self.markets).isna().all().all())
        self.save(57, home_ml={"a": -140, "b": -130, "c": -150},
                  away_ml={"a": 115, "b": 110, "c": 125})
        rows = pd.concat([self.rows.assign(Sportsbook="a"), self.rows.assign(Sportsbook="b"),
                          self.rows.assign(ML_Home=-119)])
        prices = closing_value(rows, self.markets)
        self.assertEqual(list(prices.index), [3, 3, 3])
        p = no_vig(-140, 115)
        self.assertEqual(prices.close_books.iloc[0], 3)
        self.assertAlmostEqual(prices.close_probability.iloc[0], p)
        self.assertAlmostEqual(prices.clv_home.iloc[0], edge(p, -120))
        self.assertAlmostEqual(prices.clv_away.iloc[0], edge(1-p, 105))
        self.assertTrue(prices.iloc[1:].isna().all().all())
        self.save(58, market_status={"moneyline": {"b": "suspended"}})
        self.save(59)
        self.assertTrue(closing_value(self.rows, self.markets).isna().all().all())

    def test_cached_or_rescheduled_closing_pair_is_unusable(self):
        self.save(55)
        self.rows["cutoff"] = self.now + timedelta(minutes=55)
        self.save(57, provider_time={"a": (self.now + timedelta(minutes=55)).isoformat()})
        self.assertTrue(closing_value(self.rows, self.markets).isna().all().all())
        self.save(58, date=(self.tip + timedelta(minutes=10)).isoformat())
        self.assertTrue(closing_value(self.rows, self.markets).isna().all().all())

    def test_scheduled_replay_waits_for_reference_and_never_uses_a_later_price(self):
        self.save(30)
        self.save(50, home_ml={"a": -140}, away_ml={"a": 115})
        self.save(57)
        self.save(59, status="started")
        pending = clv(self.con, self.day, self.now + timedelta(minutes=57))["games"][0]
        self.assertFalse(pending["due"])
        self.assertEqual(pending["offers"], [])
        offers = clv(self.con, self.day, self.tip)["games"][0]["offers"]
        self.assertEqual([o["minutes"] for o in offers], [30, 30, 30, 10])
        self.assertAlmostEqual(offers[-1]["clv_away"], edge(1 - no_vig(-120, 105), 115))
        stale = clv(self.con, self.day, self.tip, max_age_seconds=59)["games"][0]["offers"]
        self.assertEqual(len(stale), 4)
        self.assertTrue(all(o["clv_home"] is None for o in stale))
