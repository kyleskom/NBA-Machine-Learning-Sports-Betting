"""Calibration for trusted, locally trained XGBoost models and the two shipped pairs."""

import hashlib
import logging

import joblib
import numpy as np
from scipy.special import expit

logger = logging.getLogger(__name__)

# The two bundled sklearn files reference __main__.BoosterWrapper. Replay their
# verified sigmoid parameters only for the matching model and companion files.
# Each key is the SHA-256 of a JSON booster. See docs/MASTER_CLEANUP_TODO.md.
BUNDLED = {
    "87b1438f03228cdd3e5ee9a199e489a18302bb25de8b9bc7387ae915846b3b62": (
        "74a8001e797b0acbd349e1f278d35246806cf2339b4c2e037238f365cc4486ca",
        [(-5.183523741450207, 2.345029491745128)],
    ),
    "bf3a7041489d8a64ba83a7619dc27cb2f654e0c0c88fec6d77f07163d4070411": (
        "64b84afd7d89f5538ed8e7797bad034103ccd1919c2e649253cddef48e97f308",
        [
            (-0.23160854573855522, 0.17197196378751714),
            (-0.1292072518583368, 0.04054275943895735),
            (0.0022155502371700416, 4.748058558872595),
        ],
    ),
}


def calibrated_scores(raw, parameters):
    # Match sklearn's float32 sigmoid followed by float64 class normalization.
    a, b = np.asarray(parameters, dtype=raw.dtype).T
    scores = raw[:, 1:] if len(parameters) == 1 else raw
    mapped = expit(-(a * scores + b)).astype(float)
    if len(parameters) == 1:
        return np.column_stack([1 - mapped[:, 0], mapped[:, 0]])
    return mapped / mapped.sum(axis=1, keepdims=True)


def load_calibration(model_path, companion):
    if not companion.exists():
        logger.info("No calibration for %s. Using raw probabilities.", model_path.name)
        return None
    known = BUNDLED.get(hashlib.sha256(model_path.read_bytes()).hexdigest())
    if known:
        expected, parameters = known
        if hashlib.sha256(companion.read_bytes()).hexdigest() == expected:
            return parameters
        logger.warning("Mismatched calibration for %s. Using raw probabilities.", model_path.name)
        return None

    # As with Keras models, only install artifacts from trusted training runs.
    try:
        return joblib.load(companion).predict_proba
    except Exception as error:
        logger.warning("Cannot load %s (%s). Using raw probabilities.",
                       companion.name, type(error).__name__)
        return None
