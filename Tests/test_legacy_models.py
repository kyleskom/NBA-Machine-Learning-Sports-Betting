import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.Utils import legacy_models as contract
from src.Utils.legacy_predictions import predict_batch, print_predictions


def mock_frame():
    return pd.DataFrame(np.ones((2, 106)), columns=contract.features("nn", False))


class LegacyContracts(unittest.TestCase):
    def test_order_totals_and_no_targets(self):
        frame = mock_frame().assign(Score=-1, OU=220)
        frame["Days-Rest-Away"] = 2
        frame = frame[frame.columns[::-1]]
        xgb = contract.matrix(frame, "xgb", True)
        np.testing.assert_array_equal(xgb[0, -3:], [220, 1, 2])
        nn = contract.matrix(frame, "nn", True)
        np.testing.assert_allclose(nn[0, -3:] / nn[0, 0], [1, 2, 220])
        np.testing.assert_array_equal(contract.matrix(frame, "xgb", False)[0, -2:], [1, 2])

    def test_reject_corrupt_features(self):
        frame = mock_frame()
        for invalid in (frame.drop(columns="GP"), frame.assign(GP=np.inf),
                        pd.concat([frame, frame[["GP"]]], axis=1)):
            with self.subTest(columns=len(invalid.columns)), self.assertRaises(ValueError):
                contract.matrix(invalid, "xgb", False)

    def test_reject_changed_model(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "selected.json"
            config = json.loads(contract.MANIFEST.read_text())
            config["nn_ml"]["sha256"] = "wrong"
            manifest.write_text(json.dumps(config))
            with patch.object(contract, "MANIFEST", manifest), self.assertRaisesRegex(ValueError, "checksum"):
                contract.selected_model("nn", False)

    def test_push_and_partial_prices(self):
        def predict(values, totals):
            return np.tile([0.2, 0.1, 0.7] if totals else [0.75, 0.25], (len(values), 1))

        lines = [None, 211]
        probs = predict_batch(mock_frame(), lines, "xgb", predict)
        output = io.StringIO()
        with redirect_stdout(output):
            print_predictions(probs, lines, [("A", "B"), ("C", "D")], [None, -120], [100, None], True)
        self.assertIn("Total unavailable", output.getvalue())
        self.assertIn("PUSH 211", output.getvalue())
        self.assertIn("A EV: unavailable", output.getvalue())
        self.assertIn("B (75.0%)", output.getvalue())

    @unittest.skipUnless(find_spec("xgboost"), "requires legacy dependencies")
    def test_shipped_xgb_calibrated_regression(self):
        from src.Predict import XGBoost_Runner
        ml, totals = XGBoost_Runner.predict(mock_frame(), [220, None])
        # Reference outputs from the pinned pregame pair after calibration.
        np.testing.assert_allclose(ml[0], [0.38364562, 0.61635438], atol=1e-6)
        np.testing.assert_allclose(totals[0], [0.52514694, 0.46936664, 0.00548642], atol=1e-6)
        self.assertTrue(np.isnan(totals[1]).all())

    @unittest.skipUnless(find_spec("tensorflow"), "requires legacy dependencies")
    def test_shipped_networks_batch(self):
        from src.Predict import NN_Runner
        ml, totals = NN_Runner.predict(mock_frame(), [220, 230])
        self.assertEqual(ml.shape, (2, 2))
        self.assertEqual(totals.shape, (2, 3))


@unittest.skipUnless(find_spec("sklearn"), "requires legacy dependencies")
class LegacyTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = import_module("src.Train-Models.train")

    def test_day_boundaries(self):
        dates = np.repeat(np.arange(14), 3)
        i = self.train.cut(dates, 0.1)
        self.assertLess(dates[i - 1], dates[i])
        for train, valid in self.train.folds(dates[:i], 3):
            self.assertLess(dates[train].max(), dates[valid].min())

    def test_same_day_or_unknown_cutoff_rejected(self):
        frame = mock_frame().assign(Date="2025-11-05")
        frame["Home-Team-Win"] = [0, 1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.sqlite"
            with sqlite3.connect(path) as con:
                frame.to_sql("unknown", con, index=False)
                frame.assign(SnapshotDate=frame.Date).to_sql("same", con, index=False)
                frame.assign(SnapshotDate="2025-11-04").to_sql("prior", con, index=False)
            for table in ("same", "unknown"):
                with self.assertRaisesRegex(ValueError, "Snapshot"):
                    self.train.load_data(table, "xgb", False, path)
            X, y, _ = self.train.load_data("prior", "xgb", False, path)
            self.assertEqual(X.shape, (2, 106))
            np.testing.assert_array_equal(y, [0, 1])

    @unittest.skipUnless(find_spec("xgboost"), "requires XGBoost")
    def test_json_calibration_matches_sklearn(self):
        from sklearn.calibration import CalibratedClassifierCV
        import xgboost as xgb

        X = np.random.default_rng(42).normal(size=(100, 4))
        for classes in (2, 3):
            y = np.arange(len(X)) % classes
            booster = xgb.train(
                {"num_class": classes, "objective": "multi:softprob", "nthread": 1},
                xgb.DMatrix(X[:60], label=y[:60]), num_boost_round=3,
            )
            model = self.train.BoosterEstimator(booster, classes)
            for method in ("isotonic", "sigmoid"):
                calibrated = CalibratedClassifierCV(model, method=method, cv="prefit").fit(X[60:], y[60:])
                maps = json.loads(json.dumps(self.train.export_calibration(calibrated)))
                actual = contract.calibrate(model.predict_proba(X), maps)
                np.testing.assert_allclose(actual, calibrated.predict_proba(X), atol=1e-7)
