import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import expit

from src.forecast.trees import CONFIGS, predict_saved, predict_variant


class TestTreeVariants(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(1200, 4))
        self.y = (self.x[:, 0] > 0).astype(int)
        self.test = rng.normal(size=(110, 4))

    def test_grid_is_distinct_and_json_serializable(self):
        self.assertEqual(len(set(json.dumps(v, sort_keys=True) for v in CONFIGS.values())), len(CONFIGS))
        self.assertGreaterEqual(sum(v["family"] == "xgb" for v in CONFIGS.values()), 6)
        self.assertGreaterEqual(sum(v["family"] == "extra" for v in CONFIGS.values()), 2)

    def test_bad_shapes_labels_family_and_nonfinite_inputs(self):
        params = CONFIGS["xgb-1"]
        for args in [
            (self.x, self.y, self.test, 0, 0, {"family": "unknown"}),
            (self.x, self.y, self.test, np.nan, 0, params),
            (self.x, self.y, self.test, 0, [0], params),
            (self.x, self.y, self.test[:, :-1], 0, 0, params),
            (self.x, self.y, self.test * np.nan, 0, 0, params),
            (self.x, self.y * 0, self.test, 0, 0, params),
            (self.x, self.y[:-1], self.test, 0, 0, params),
        ]:
            with self.assertRaises(ValueError):
                predict_variant(*args)

    def check_family(self, name):
        params = CONFIGS[name]
        original = params.copy()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fit"
            # Zero offset is the totals case.
            p = predict_variant(self.x, self.y, self.test, 0, 0, params, save=folder)
            self.assertEqual(p.shape, (len(self.test),))
            self.assertTrue(((p > 0) & (p < 1)).all())
            positive = self.test[:, 0] > 0
            self.assertGreater(p[positive].mean(), p[~positive].mean())
            self.assertEqual(params, original)
            self.assertEqual(json.loads((folder / "params.json").read_text()), original)
            self.assertTrue(json.loads((folder / "model.json").read_text()))
            np.testing.assert_allclose(predict_saved(self.test, 0, folder), p, rtol=0, atol=1e-7)
            self.assertTrue((predict_saved(self.test, .25, folder) >= p).all())
            with self.assertRaises(ValueError):
                predict_saved(self.test[:, :1], 0, folder)
            np.testing.assert_array_equal(p, predict_variant(self.x, self.y, self.test, 0, 0, params))
            # A near-perfect baseline makes the train residual negligible.
            # Keeping the same labels and features should then reproduce new market odds.
            train_base = np.where(self.y, 15., -15.)
            test_base = np.linspace(-3, 3, len(self.test))
            p = predict_variant(self.x, self.y, self.test, train_base, test_base, params, save=folder)
            np.testing.assert_allclose(p, expit(test_base), rtol=0, atol=1e-6)
            np.testing.assert_allclose(p, predict_saved(self.test, test_base, folder), rtol=0, atol=1e-7)

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "Optional XGBoost dependency")
    def test_xgboost_baseline_and_round_trip(self):
        self.check_family("xgb-6")

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional sklearn dependency")
    def test_extra_trees_baseline_and_round_trip(self):
        self.check_family("extra-3")
