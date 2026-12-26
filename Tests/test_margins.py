"""Continuous scores, matching prices and prior-only spread calibration."""
from datetime import date
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast import margins


class MarginTests(unittest.TestCase):
    def test_signed_handicap_push_and_actual_payout(self):
        row = pd.Series(dict(SpreadHome=-4, SpreadHomeOdds=135, SpreadAwayOdds=-150, Win_Margin=6))
        errors = [-1, 0, 0, 1]
        self.assertEqual(margins._cover(4, -4, errors),
                         dict(home_cover=.25, away_cover=.25, push=.5))
        self.assertEqual(margins._cover(4, -4.5, errors),
                         dict(home_cover=.25, away_cover=.75, push=0.))
        self.assertEqual(margins._ticket(row, 8, errors), ("home", 1.35, 1.35))
        self.assertEqual(margins._ticket(row, 1, errors)[2], -1)
        row.Win_Margin = 4
        self.assertEqual(margins._ticket(row, 8, errors)[2], 0.)
        with self.assertRaises(ValueError):
            margins._cover(4, -3.25, errors)

    def test_unpriced_lines_and_later_scores_cannot_affect_spread_tickets(self):
        rows = pd.DataFrame(dict(Date=[f"{year}-11-11" for year in range(2023, 2027)],
                                 Home="BOS", Away="NYK", Win_Margin=[5, 1, 4, 6],
                                 fair=.5, Spread=1.5))
        x = pd.DataFrame(0., index=rows.index, columns=["market", "market_tail"])
        quotes = pd.DataFrame(dict(SpreadFair=[None, None, .8, None], SpreadHome=-4.5,
                                   SpreadHomeOdds=125, SpreadAwayOdds=-145))
        manifest = dict(data_sha256="test", models={"xgb": {}, "neural": {}})

        def fit(train, labels, held, family, seeds, dest=None):
            self.assertEqual(list(train.index), list(labels.index))
            if dest is None:
                self.assertLess(max(train.index), min(held.index))
            return held.market.to_numpy() * 5

        with TemporaryDirectory() as temp, patch.object(margins, "spread_prices", return_value=quotes), \
                patch.object(margins, "_fit", side_effect=fit), patch("builtins.print"):
            path = Path(temp)
            for margin in [4, 7]:
                rows.loc[2, "Win_Margin"] = margin
                result = margins.compare(rows, x, date(2025, 9, 30), path, manifest, list(x))
                detail = pd.read_csv(path / "margin-predictions.csv")
                first, second = detail.iloc[:2].itertuples(index=False)
                self.assertEqual(first.side, "home")
                self.assertAlmostEqual(first.repriced, 5 * np.log(4))
                self.assertEqual(first.predicted, 0)
                self.assertEqual(first.units, -1 if margin == 4 else 1.25)
                self.assertTrue(pd.isna(second.units))
                self.assertEqual(result.query("period == 'all'").priced_games.tolist(), [1, 1])
                self.assertEqual(manifest["models"]["xgb"]["margin"]["errors"], [1.])

    @unittest.skipUnless(find_spec("tensorflow") and find_spec("xgboost"), "full model runtimes")
    def test_regression_exports_reproduce_signed_points(self):
        x = pd.DataFrame({"market": np.tile([-1., 1.], 40)})
        y = x.market * 7
        with TemporaryDirectory() as temp:
            for family in margins.ENGINES:
                spec = dict(columns=["market"], seeds=[7])
                manifest = dict(data_sha256="test", models={family: {"margin": spec}})
                dest = Path(temp) / "test" / family / "margin"
                expected = margins._fit(x, y, x[:2], family, spec["seeds"], dest)
                actual = margins.predict(x[:2], family, manifest, Path(temp))
                np.testing.assert_allclose(actual, expected, atol=1e-5)
                self.assertLess(actual[0], -1.)
                self.assertGreater(actual[1], 1.)
