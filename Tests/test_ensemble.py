"""Forward-only probability calibration, selection and saved model contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.forecast import ensemble, player_models, tuning


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "Date": [f"{year}-11-{i:02}" for year in range(2023, 2027) for i in (1, 2)],
            "ML_Home": -110, "ML_Away": -110, "Home-Team-Win": [0, 1] * 4,
        })
        self.y = self.rows["Home-Team-Win"]

    def test_calibration_never_sees_current_or_later_labels(self):
        p = pd.Series([.3, .6, .4, .7, .35, .45], index=range(2, 8))
        scored, history = ensemble.walk_forward(self.rows, self.y, p, [2025, 2026])
        self.assertEqual(scored.index.tolist(), [4, 5, 6, 7])
        self.assertEqual(history["2025"]["games"], 2)
        self.assertEqual(history["2026"]["through"], "2025-11-02")
        revised = self.y.copy()
        revised.loc[4:] = 1
        replay, changed = ensemble.walk_forward(self.rows, revised, p, [2025, 2026])
        pd.testing.assert_series_equal(scored.iloc[:2], replay.iloc[:2])
        self.assertNotEqual(history["2026"], changed["2026"])
        with self.assertRaises(ValueError):
            ensemble.fit_calibration([.5, np.nan], [0, 1])

    def test_future_movement_cannot_change_prior_feature_selection(self):
        x = pd.DataFrame({"market": np.arange(8), "move_spread": [0]*5 + [1, 2, 3]})
        seen = []

        def fit(train, y, test, offset, base, params, save=None):
            self.assertLess(train[:, 0].max(), test[:, 0].min())
            seen.append(train.shape[1])
            return np.full(len(test), params["seed"] / 10)

        targets = self.y, x.market, x.market >= 0
        members = ensemble.member_predictions(self.rows, x, targets, [2025, 2026], {"seed": 1}, fit)
        self.assertEqual(seen, [1, 1, 2] * ensemble.MEMBERS)
        np.testing.assert_allclose(members.mean(axis=1), .3)

    def test_reload_averages_members_before_calibration(self):
        names = player_models.columns("moneyline")["impact"]
        frame = pd.DataFrame(0., index=[0], columns=names)
        spec = dict(columns=names, seeds=[7, 8], calibration=dict(intercept=.1, slope=.97))
        for family, engine in [("neural", player_models.neural), ("xgb", player_models.trees)]:
            manifest = dict(data_sha256="fixture", models={family: {"moneyline": spec}})
            with patch.object(engine, "predict_saved", side_effect=[np.array([.4]), np.array([.8])]) as read:
                result = player_models.predict(frame, "moneyline", family, manifest, Path("test"))
            self.assertEqual([call.args[-1].name for call in read.call_args_list], ["7", "8"])
            self.assertAlmostEqual(result[0], expit(.1 + .97 * logit(.6)))

    def test_return_trial_abstains_on_sparse_validation(self):
        matrix = pd.DataFrame({"market": np.zeros(8)})
        targets = self.y, matrix.market, matrix.market >= 0
        def fit(train, labels, test, offset, base, params, save=None):
            return np.full(len(test), .7)
        with TemporaryDirectory() as temp, patch.object(tuning, "variants", return_value=[
                ("xgb", "small", {"seed": 1}, fit)]):
            self.assertIsNone(ensemble.return_trial(self.rows, matrix, targets, "xgb", [2025], Path(temp)))
            grid = pd.read_csv(Path(temp) / "xgb-return-validation.csv")
            self.assertEqual(grid.bets.tolist(), [2])
            self.assertFalse(grid.selected.any())
