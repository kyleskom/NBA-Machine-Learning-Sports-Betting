"""Quarterly availability forecasts must be identical before and after tip."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.forecast import dynamic_availability as da


def roster(days=("2025-10-01",)):
    records = []
    for day in days:
        for team in (team_id("BOS"), team_id("NYK")):
            for i, status in enumerate((0., .25, .5, .9, 1., 1., 1., 1., 1., 1.)):
                records.append(dict(
                    Date=day, team=team, pid=f"nba:{team}{i}", baseline=24., adjusted=0. if not i else 240/9,
                    average=22., last=22., recent=22., appearances=8, history_games=10, variability=3.,
                    listed=i < 4, reason="Left knee soreness" if i < 4 else "", status_weight=status,
                    minute_cap=15 if i == 1 else 48, team_gap=1, days_since_played=2, week_minutes=99.,
                    lead_minutes=140., out_minutes=24., creation=.6 + .03 * i, perimeter=.1,
                    actual=30. if i >= 2 else 0.))
    return pd.DataFrame(records)


class TestDynamicAvailability(unittest.TestCase):
    def test_status_prior_ignores_the_target_quarter(self):
        from scipy.special import expit
        train = np.array([True, True, False, False])
        status = np.array([.25, .25, .25, .9])
        p = expit(da._prior(status, np.array([0., 0., 37., 0.]), train))
        np.testing.assert_allclose(p, [2.5/12, 2.5/12, 2.5/12, .9])

    def test_minutes_distribution_and_aggregate(self):
        players = da.distributions(roster())
        self.assertNotIn("actual", players)
        np.testing.assert_allclose(players.groupby("team").minutes.sum(), 240.)
        self.assertTrue((players.conditional_minutes <= players.minute_cap).all())
        self.assertTrue((players.play_probability.between(0, 1)).all())
        self.assertTrue((players.loc[players.status_weight == 0, ["minutes", "minute_sd"]] == 0).all().all())
        p = players.play_probability
        np.testing.assert_allclose(p * players.conditional_minutes, players.minutes)
        np.testing.assert_allclose(players.minute_sd ** 2, p * players.conditional_sd ** 2 +
                                   p * (1 - p) * players.conditional_minutes ** 2)
        games = pd.DataFrame([dict(Date="2025-10-01", Home="BOS", Away="NYK")], index=[47])
        features = da.aggregate(games, players)
        np.testing.assert_allclose(features.loc[47, da.COLUMNS], 0.)
        self.assertGreater(features.loc[47, "dynamic_uncertainty_sum"], 0)
        with self.assertRaisesRegex(ValueError, "Missing"):
            da.aggregate(games, players.iloc[:10])

    def test_redistribute_probability_only_if_needed(self):
        players = roster().iloc[:10].copy()
        players["minute_cap"] = 48
        players.loc[5:, "status_weight"] = 0.
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            da.distributions(players)
        players.loc[5, "status_weight"] = .25
        result = da.distributions(players)
        np.testing.assert_allclose(result.loc[1:5, "minutes"], 48.)
        with self.assertRaisesRegex(ValueError, "unique"):
            da.distributions(pd.concat([players, players]))

    @unittest.skipUnless(find_spec("xgboost"), "requires optional XGBoost")
    def test_intra_quarter_targets_are_invisible_even_on_a_later_day(self):
        days = pd.date_range("2025-04-01", periods=185).strftime("%Y-%m-%d")
        players = roster(days).sample(frac=1, random_state=42)
        first = da.distributions(players, first="2025-10-01")
        players.loc[players.Date >= "2025-10-01", "actual"] = np.nan
        second = da.distributions(players, first="2025-10-01")
        pd.testing.assert_frame_equal(first, second)
        self.assertLess(first[first.status_weight == .25].play_probability.mean(),
                        first[first.status_weight == 1].play_probability.mean())

    def test_live_filters_training_receipts_and_skips_current_target(self):
        games = pd.DataFrame([dict(Date="2025-10-01", Home="BOS", Away="NYK",
                                   tip=pd.Timestamp("2025-10-01T23:00:00Z"))])
        observed = pd.Timestamp("2025-10-01T21:00:00Z")
        current = roster().assign(actual=np.nan)
        with patch.object(da, "schedule", return_value=games), \
                patch.object(da.availability, "build_reports", side_effect=[
                    (None, None, None, pd.DataFrame()), (None, None, None, current)]) as reports:
            result = da.build_distributions(games, observed=observed)
        self.assertEqual(len(result), len(current))
        prior, live = reports.call_args_list
        self.assertTrue(prior.args[0].empty)
        self.assertEqual(prior.kwargs["received_by"], observed)
        self.assertEqual(live.kwargs, dict(observed=observed, projected=True))

    def test_scores_include_unanticipated_minutes_and_status_rates(self):
        players = roster()
        predicted = da.distributions(players)
        known = (players.actual - players.adjusted).abs().sum()
        rotations = players[["Date", "team"]].drop_duplicates().assign(
            players=11, baseline_error=30., adjusted_error=known / 2 + 10.)
        metrics = da.evaluate(predicted, players, rotations).iloc[-1]
        self.assertEqual(metrics.player_games, 22)
        self.assertAlmostEqual(metrics.dynamic_mae, ((players.actual - predicted.minutes).abs().sum() + 20) / 22)
        self.assertEqual(metrics.doubtful_played, 0.)
        self.assertEqual(metrics.questionable_played, 1.)
        self.assertEqual(metrics.uncertain_players, 6)
