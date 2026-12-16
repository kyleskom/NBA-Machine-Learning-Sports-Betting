import io
import unittest
import zipfile
from pathlib import Path

import h5py
import joblib
import numpy as np
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from src.Utils.model_loader import _rebuild_from_archive
from src.Utils.xgb_calibration import BoosterWrapper


MODEL_DIR = Path(__file__).resolve().parents[1] / "Models" / "NN_Models"


class TestModelCompatibility(unittest.TestCase):
    def test_prefit_calibration_round_trip(self):
        X = np.arange(90).reshape(30, 3)
        y = np.arange(30) % 3
        booster = xgb.train(
            {"objective": "multi:softprob", "num_class": 3, "nthread": 1},
            xgb.DMatrix(X[:18], label=y[:18]),
            num_boost_round=2,
        )
        for estimator in (
            BoosterWrapper(booster, 3),
            LogisticRegression(multi_class="multinomial").fit(X[:18], y[:18]),
        ):
            with self.subTest(estimator=type(estimator).__name__):
                calibrated = CalibratedClassifierCV(estimator, cv="prefit").fit(X[18:], y[18:])
                buffer = io.BytesIO()
                joblib.dump(calibrated, buffer)
                buffer.seek(0)
                restored = joblib.load(buffer)
                np.testing.assert_allclose(restored.predict_proba(X), calibrated.predict_proba(X))

    def test_rebuild_restores_all_shipped_weights(self):
        for kind in ("ML", "OU"):
            path = next(MODEL_DIR.glob(f"Trained-Model-{kind}-*.keras"))
            with self.subTest(kind=kind), zipfile.ZipFile(path) as archive:
                model = _rebuild_from_archive(path)
                with h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r") as weights:
                    layers = weights["_layer_checkpoint_dependencies"]
                    for layer in model.layers:
                        for index, value in enumerate(layer.get_weights()):
                            np.testing.assert_array_equal(value, layers[f"{layer.name}/vars/{index}"][()])

    def test_rebuild_rejects_missing_layer(self):
        path = next(MODEL_DIR.glob("Trained-Model-ML-*.keras"))
        damaged = io.BytesIO()
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(damaged, "w") as target:
            target.writestr("config.json", source.read("config.json"))
            weights = io.BytesIO(source.read("model.weights.h5"))
            with h5py.File(weights, "r+") as handle:
                del handle["_layer_checkpoint_dependencies/dense"]
            target.writestr("model.weights.h5", weights.getvalue())
        with self.assertRaisesRegex(ValueError, "dense"):
            _rebuild_from_archive(damaged)
