"""Synthetic pregame receipts, clock boundaries and paired sportsbook lines."""
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.Utils.Expected_Value import no_vig
from src.markets import connect, ingest
from src.markets.movement import COLUMNS, build_movement, movement, spread_prices


class MovementTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "board.sqlite"
        self.con = connect(self.path)
        self.addCleanup(self.con.close)
        self.day = date(2026, 12, 25)
        self.now = datetime.fromisoformat("2026-12-25T19:00:00-05:00")
        self.tip = self.now + timedelta(hours=1)
        self.game = dict(home_team="MIN", away_team="OKC", date=self.tip.isoformat(), status="scheduled",
                         home_ml={"a": -120, "b": -115}, away_ml={"a": 105, "b": 100},
                         home_spread={"a": -2.5}, away_spread={"a": 2.5},
                         home_spread_odds={"a": -110}, away_spread_odds={"a": -110},
                         total={"b": 223}, over_odds={"b": -115}, under_odds={"b": -105})
        self.rows = pd.DataFrame([dict(Date=str(self.day), Home="MIN", Away="OKC",
                                       tip=self.tip, cutoff=self.now)], index=[7])

    def save(self, minutes, **changes):
        ingest(self.con, self.day, [dict(self.game, **changes)], self.now + timedelta(minutes=minutes),
               scheduled=[self.game])

    def test_as_of_anchors_are_same_book_and_never_switch_to_future_quotes(self):
        self.save(-60)
        self.save(-30, total={"b": 230})
        self.save(0, home_ml={"a": -140, "c": -120}, away_ml={"a": 115, "c": 105},
                  home_spread={"a": -3.5}, away_spread={"a": 3.5}, total={"b": 221})
        moves = build_movement(self.rows, self.path)
        self.assertEqual(list(moves), COLUMNS)
        self.assertAlmostEqual(moves.at[7, "move_moneyline"], no_vig(-140, 115) - no_vig(-120, 105))
        self.assertEqual(moves.iloc[0, 1:].tolist(), [-1., -2., 1., 1., 1.])
        self.save(1, status="Final", home_score=101, away_score=100)
        pd.testing.assert_frame_equal(moves, build_movement(self.rows.rename(columns={"cutoff": "observed"}),
                                                          self.path))
        future = self.rows.assign(cutoff=self.now + timedelta(minutes=1))
        self.assertFalse(build_movement(future, self.path).to_numpy().any())

    def test_no_observation_is_distinct_from_no_change(self):
        self.save(-20)
        self.save(0)
        result = movement(self.con, self.day, self.now)
        self.assertEqual(result["games_with_movement"], dict(moneyline=1, spread=1, total=1))
        self.assertEqual(build_movement(self.rows, self.path).iloc[0].tolist(), [0, 0, 0, 2, 1, 1])
        for rows in [self.rows.drop(columns="cutoff"), self.rows.assign(tip=self.tip + timedelta(minutes=1)),
                     self.rows.assign(cutoff=self.now + timedelta(minutes=6))]:
            self.assertFalse(build_movement(rows, self.path).to_numpy().any())
        missing = self.path.with_name("missing.sqlite")
        self.assertFalse(build_movement(self.rows, missing).to_numpy().any())
        self.assertFalse(missing.exists())

    def test_revisions_suspension_and_cached_provider_clock(self):
        self.save(-30, date=(self.tip - timedelta(minutes=1)).isoformat())
        provider = (self.now - timedelta(minutes=3)).isoformat()
        self.save(-2, provider_time={"a": provider})
        self.save(0, provider_time={"a": provider}, market_status={"total": {"b": "suspended"}},
                  away_ml={"a": 105})
        self.assertFalse(build_movement(self.rows, self.path).to_numpy().any())

    def test_regressed_or_repeated_update_after_the_anchor_is_not_movement(self):
        self.save(-10)
        self.save(-1, home_ml={"a": -130, "b": -115})
        self.save(0, home_ml={"a": -140, "b": -110},
                  provider_time={"a": (self.now - timedelta(minutes=2)).isoformat(),
                                 "b": (self.now - timedelta(minutes=1)).isoformat()})
        self.assertFalse(build_movement(self.rows, self.path).to_numpy().any())

    def test_spread_requires_one_book_one_request_and_two_sides(self):
        self.save(-60)
        self.save(0, home_ml={"b": -120})
        rows = pd.concat([self.rows.assign(Sportsbook=b) for b in ["b", "A", None]])
        pairs = spread_prices(rows, self.path)
        self.assertEqual(pairs.index.tolist(), [7, 7, 7])
        self.assertTrue(pairs.iloc[0].isna().all())
        self.assertEqual(pairs.SpreadHome.iloc[1:].tolist(), [-2.5, -2.5])
        self.assertTrue(pairs.SpreadFair.isna().all())
        self.save(1)
        future = self.rows.assign(cutoff=self.now + timedelta(minutes=1))
        self.assertAlmostEqual(spread_prices(future, self.path).at[7, "SpreadFair"], no_vig(-120, 105))
        self.con.execute("UPDATE quotes SET received_at='2099-12-31T00:00:00Z' "
                         "WHERE market='spread' AND side='away'")
        self.con.commit()
        self.assertTrue(spread_prices(future, self.path).isna().all().all())
