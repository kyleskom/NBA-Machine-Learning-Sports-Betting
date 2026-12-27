import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.model_heatmap import diagnostics, render
from scripts.price_audit import compare
from src.forecast import accuracy, study, train, tuning
from src.Players.identity import team_id


class ResearchTests(unittest.TestCase):
    def test_rest_uses_prior_games_across_venues_and_gaps_without_duplicates(self):
        rows = pd.DataFrame({"Date": ["2025-11-10", "2025-11-08"], "Home": ["BOS", "ATL"],
                             "Away": ["ATL", "BOS"], "Days-Rest-Home": 1, "Days-Rest-Away": 1})
        schedule = pd.DataFrame({"Date": ["2025-11-09", "2025-11-11"],
                                 "Home": ["CLE", "BOS"], "Away": ["ATL", "CLE"]})
        boxes = pd.DataFrame({"Date": ["2025-11-04", "2025-11-09"],
                              "TEAM_ID": [team_id("BOS"), team_id("ATL")]})
        fixed = study.rebuild_rest(rows, schedule, boxes)
        self.assertEqual(fixed["Days-Rest-Home"].tolist(), [2, 7])
        self.assertEqual(fixed["Days-Rest-Away"].tolist(), [1, 4])
        self.assertEqual(rows["Days-Rest-Home"].tolist(), [1, 1])

    def test_fixed_stake_cap_and_haircut(self):
        rows = pd.DataFrame({"Date": "2025-12-01", "ML_Home": [-200, -600, -500, -110],
                             "ML_Away": [170, 450, 400, -110], "Home-Team-Win": [1, 0, 0, 1]})
        ledger = study.policy(rows, [.8, .5, .6, .2], cap=4)
        self.assertEqual(ledger.pick.tolist(), ["home", "pass", "away", "away"])
        np.testing.assert_allclose(ledger.stressed, [.495, 0, 3.96, -1])
        stats = study.summary(rows, ledger, 100)
        self.assertEqual(stats["bets"], 3)
        self.assertAlmostEqual(stats["without_best"], -.505)
        self.assertAlmostEqual(stats["drawdown"], 1)
        with self.assertRaises(ValueError):
            study.policy(rows, [0, 1, 1, np.nan])

    def test_push_and_missing_total_prices_are_unscored(self):
        rows = pd.DataFrame({"Score": [210, 211, 209, 210], "OU": 210,
                             "OverOdds": [-110, None, -110, -110], "UnderOdds": -110})
        y, _, eligible = tuning.inputs(rows, None, "total")
        self.assertEqual(eligible.tolist(), [False, True, True, False])
        ledger = tuning.tickets(rows, pd.Series([.9, .9, .1, .1]), "total")
        self.assertEqual(ledger.index.tolist(), [2])
        self.assertEqual(ledger.pick.iloc[0], "under")
        self.assertAlmostEqual(ledger.stressed.iloc[0], .9)
        self.assertEqual(y[1], 1)

    def test_missing_scores_and_lines_never_become_winning_unders(self):
        rows = pd.DataFrame(dict(Score=[np.nan, 213, 0, 211, 212, 209],
                                 OU=[210, np.nan, 210, np.inf, 210.25, 210],
                                 OverOdds=-110, UnderOdds=-110), index=range(10, 16))
        labels, _, eligible = tuning.inputs(rows, None, "total")
        self.assertEqual(eligible[eligible].index.tolist(), [15])
        self.assertTrue(labels[~eligible].isna().all())
        ledger = tuning.tickets(rows, pd.Series(.1, index=rows.index), "total")
        self.assertEqual(ledger.index.tolist(), [15])
        self.assertEqual(ledger.pick.iloc[0], "under")

    def test_fold_rejects_misaligned_features_and_labels(self):
        rows = pd.DataFrame({"Date": ["2024-11-01", "2024-11-02", "2025-12-01"],
                             "Home-Team-Win": [1, 0, 0], "fair": .5})
        features = pd.DataFrame({"market": [0., 0., 0.]})
        y, offset, eligible = tuning.inputs(rows, features, "moneyline")
        for x, labels in [(features.iloc[::-1], y), (features, y.iloc[::-1])]:
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                tuning.predict_fold(rows, x, labels, offset, eligible, 2025, {}, None)

    def test_saturated_single_precision_probabilities_and_empty_totals(self):
        p = np.array([1, 0], dtype=np.float32)
        with np.errstate(divide="raise", invalid="raise"):
            self.assertAlmostEqual(train.metrics([1, 0], p)["log_loss"], 0.)
            self.assertTrue(np.isfinite(train.metrics([0, 1], p)["log_loss"]))
            delta = accuracy.paired([1, 0], [.5, .5], p, ["day"] * 2, draws=0)
            self.assertAlmostEqual(delta["gain"], np.log(2))
        self.assertIsNone(train.metrics([], [])["log_loss"])
        with self.assertRaises(ValueError):
            train.metrics([0, 1], [np.nan, 1])
        with self.assertRaises(ValueError):
            train.metrics([1], [.4, .5])

    def test_family_selection(self):
        table = pd.DataFrame({"key": ["a", "b", "c", "d"], "bets": [1, 200, 200, 200],
                              "log_loss": [.60, .61, .601, .6005],
                              "excluding_best_year": [100, 50, 30, 20]})
        self.assertEqual(tuning.select(table, "moneyline", .60), "c")
        self.assertEqual(tuning.select(table, "total", .60), "a")
        self.assertEqual(len(list(tuning.variants())), 22)

    def test_later_labels_cannot_choose_hyperparameters(self):
        years = [2020, *study.DEV, *study.TEST]
        dates = [f"{year}-11-01" for year in years]
        rows = pd.DataFrame(dict(Date=dates, Home="BOS", Away="ATL", HomeTeam=1, fair=.5,
                                 OU=210, OverOdds=-110, UnderOdds=-110, Score=211, Win_Margin=1,
                                 ML_Home=-110, ML_Away=-110)).rename(columns={"HomeTeam": "Home-Team-Win"})
        x = pd.DataFrame(dict(market=np.zeros(len(years)), year=years))

        def estimator(train, labels, test, base, offsets, params, save=None):
            self.assertLess(train[:, 1].max(), test[:, 1].min())
            return np.full(len(test), params["p"])

        configs = [("fake", key, {"p": value}, estimator) for key, value in [("a", .7), ("b", .3)]]
        with TemporaryDirectory() as path:
            for outcome in (1, 0):
                rows.loc[rows.index[-2:], "Home-Team-Win"] = outcome
                tuning.search(rows, x, x, "moneyline", path, configs)
                self.assertEqual(json.loads((Path(path) / "moneyline/selection.json").read_text()), {"fake": "a"})

    def test_paired_feature_benefit_sign_and_output(self):
        rows = pd.DataFrame({"Date": ["2025-12-30", "2026-12-30"]})
        frame = pd.DataFrame(diagnostics(rows, pd.Series([1., 1.]), pd.Series([.8, .7]),
                                         pd.Series([.5, .5]), "total", "nn", "Shots & pace", 20))
        self.assertTrue((frame.benefit > 0).all())
        self.assertEqual(set(frame.metric), {"loss"})
        self.assertIn("Shots &amp; pace", render(frame, 20))

    def test_price_audit_excludes_own_book_and_does_not_mix_responses(self):
        quotes = pd.DataFrame([("game", request, book, side, price)
                               for request, n in [(1, 4), (2, 3)]
                               for book in range(n)
                               for side, price in [("home", 120 if book == 0 else -110),
                                                   ("away", -130 if book == 0 else -110)]],
                              columns=["game_id", "request_id", "book", "side", "american_price"])
        result = compare(quotes)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.books.iloc[0], 4)
        self.assertAlmostEqual(result.max_peer_ev.iloc[0], .1)
        self.assertTrue(compare(quotes[quotes.side == "home"]).empty)
