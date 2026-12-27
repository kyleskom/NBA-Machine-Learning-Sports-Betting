"""Offline intervention checks for the prior Keras late-report experiment."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast import news_diagnostics as news


class TestNewsDiagnostics(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({"Date": [f"{year}-11-01" for year in range(2022, 2027)],
                                  "Home": "MIN", "Away": "OKC", "Home-Team-Win": [1, 0, 1, 0, 1],
                                  "fair": .5, "ML_Home": -110, "ML_Away": -110}, index=[1, 3, 4, 9, 13])
        self.deltas = pd.DataFrame({name: [0., 1., 2., 0., 20.] for name in news.COLUMNS}, index=self.rows.index)

    def test_paired_predictions_share_fit_and_zero_only_the_held_news(self):
        features = self.deltas.assign(team=3.)[["team", *news.COLUMNS]]

        def estimate(train, labels, held, prior, offsets, params, regression):
            np.testing.assert_array_equal(train, features.to_numpy()[:len(train)])
            np.testing.assert_array_equal(labels, self.rows["Home-Team-Win"].to_numpy()[:len(train)])
            np.testing.assert_array_equal(held[0], features.iloc[len(train)].to_numpy())
            np.testing.assert_array_equal(held[1, 1:], 0.)
            self.assertEqual(held[1, 0], held[0, 0])
            return offsets + held[:, -1] / 100.

        with patch.object(news.neural, "predict_variant", side_effect=estimate) as fit:
            raw = news.with_mask(self.rows, features)
        self.assertEqual(fit.call_count, 3 * news.ensemble.MEMBERS)
        self.assertEqual(list(raw.index), [4, 9, 13])
        np.testing.assert_allclose(raw.changes, [.52, .5, .7])
        np.testing.assert_allclose(raw.masked, .5)
        with self.assertRaisesRegex(ValueError, "schema order"):
            news.with_mask(self.rows, features.iloc[:, ::-1])

    def test_scaling_uses_only_training_rows_and_updates_each_fold(self):
        summary, z = news.support(self.rows, self.deltas)
        self.assertEqual(list(z.index), [9, 13])
        self.assertAlmostEqual(z.at[9], 1 / np.std([0, 1, 2]))
        self.assertAlmostEqual(z.at[13], (20 - .75) / np.std([0, 1, 2, 0]))
        self.assertTrue(summary[summary.year == 2026].outside_range.eq(1).all())

    def test_dropped_and_added_tickets_reconcile_including_side_reversals(self):
        rows = self.rows.iloc[-3:]
        probs = pd.DataFrame(dict(masked=[.6, .5, .6], changes=[.5, .6, .4]), index=rows.index)
        summary, detail = news.compare(rows, probs)
        effect = summary.iloc[1]
        self.assertEqual((effect.added, effect.dropped), (2, 2))
        self.assertAlmostEqual(effect.delta_units, effect.added_units - effect.dropped_units)
        data = detail.join(self.deltas).assign(max_abs_z=[1, 0, 6], direct_shift=probs.changes - probs.masked)
        with self.assertRaisesRegex(ValueError, "No-change"):
            news.by_size(data)
        data.loc[9, news.COLUMNS] = .1
        self.assertEqual(news.by_size(data).loc["over_3_sd", "direct_flips"], 1)
