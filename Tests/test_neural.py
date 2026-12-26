"""Synthetic, offline checks for the optional Keras research models."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import logit

from src.forecast.neural import CONFIGS, predict_variant


class NeuralContract(unittest.TestCase):
    def test_invalid_labels_and_inputs(self):
        x = np.zeros((4, 2))
        for y, test, offset in [([0]*4, x, 0.), ([0, 1], x, 0.),
                                ([0, 1]*2, x[:, :1], 0.), ([0, 1]*2, x, np.nan),
                                ([0, 1]*2, x, [0., 0.])]:
            with self.subTest(y=y, shape=test.shape, offset=offset), self.assertRaises(ValueError):
                predict_variant(x, y, test, 0., offset, CONFIGS["n8"])


@unittest.skipUnless(find_spec("tensorflow"), "requires optional TensorFlow")
class NeuralModels(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(96, 4))
        self.x[:, -1] = 4.0  # Column constant through training.
        self.y = (self.x[:, 0] > 0).astype(float)

    def test_fixed_moneyline_offset_and_grid(self):
        held = np.repeat(self.x[:1], 3, axis=0)
        offsets = np.array([-1., 0., 1.])
        for name, params in CONFIGS.items():
            with self.subTest(name=name):
                p = predict_variant(self.x, self.y, held, self.x[:, 2], offsets, params)
                self.assertEqual(p.shape, (3,))
                np.testing.assert_allclose(np.diff(logit(p)), [1., 1.], atol=1e-6)

    def test_total_reproducibility_and_training_only_scaling(self):
        import tensorflow as tf
        params = CONFIGS["n24x8"]
        held = np.vstack((self.x[:4], np.full((1, 4), 1e6)))
        with TemporaryDirectory() as temp:
            first = predict_variant(self.x, self.y, held, 0., 0., params, save=Path(temp))
            self.assertEqual(json.loads((Path(temp) / "params.json").read_text()), params)
            model = tf.keras.models.load_model(Path(temp) / "model.keras", compile=False)
            scale = model.get_layer("training_scale")
            np.testing.assert_allclose(scale.mean.numpy().ravel(), self.x.mean(0), atol=1e-6)
            np.testing.assert_allclose(scale.variance.numpy().ravel()[-1], 1.)
            restored = model([held, np.zeros((len(held), 1))], training=False).numpy().ravel()
            np.testing.assert_allclose(restored, first, atol=1e-6)
        # Excluding a held-out extreme value cannot change the other predictions.
        second = predict_variant(self.x, self.y, held[:-1], 0., 0., params)
        np.testing.assert_allclose(first[:-1], second, atol=1e-6)
        self.assertTrue(np.isfinite(first).all())
        self.assertFalse(np.allclose(first, .5))


if __name__ == "__main__":
    unittest.main()
