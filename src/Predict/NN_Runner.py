"""Keras inference. TensorFlow is imported only when this model is requested."""

from functools import lru_cache

import numpy as np

from src.Predict.artifacts import revision, select_model, validate_schema
from src.Predict.results import legacy_games, predict_games, print_predictions
from src.Utils.features import ordered_inputs


@lru_cache(maxsize=2)
def _load(path, medians, totals, version):
    from keras.models import load_model

    model = load_model(str(path), compile=False)
    width = model.input_shape[-1]
    validate_schema(path, "nn", totals, width)
    fill = np.loadtxt(medians) if medians.exists() else None
    if fill is not None and (fill.shape != (width,) or not np.isfinite(fill).all()):
        raise ValueError(f"Invalid training medians for {path.name}")
    return model, fill


def probabilities(frame, totals, *, normalized=None):
    import tensorflow as tf

    path = select_model("nn", totals)
    medians = path.with_suffix(".medians.txt")
    version = revision(path, path.with_suffix(".features.txt"), medians)
    model, fill = _load(path, medians, totals, version)
    if normalized is None:
        values = ordered_inputs(frame, "nn", totals)
        if fill is not None:
            values = np.where(np.isfinite(values), values, fill)
        normalized = tf.keras.utils.normalize(values, axis=1)
    return model.predict(normalized, verbose=0)


def nn_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
    """Compatibility entry point for a pre-normalized moneyline matrix."""
    matchups = legacy_games(games, todays_games_uo, home_team_odds, away_team_odds)

    def score(frame, totals):
        return probabilities(frame, totals, normalized=None if totals else data)

    results = predict_games(matchups, frame_ml, score)
    print_predictions(results, kelly_criterion, home_first=True)
    return results
