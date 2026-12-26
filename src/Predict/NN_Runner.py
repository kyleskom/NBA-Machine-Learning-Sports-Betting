from functools import lru_cache

from src.Utils.legacy_models import selected_model
from src.Utils.legacy_predictions import predict_batch, print_predictions


@lru_cache(maxsize=2)
def _load(totals):
    import tensorflow as tf

    path, calibration = selected_model("nn", totals)
    if calibration != "none":
        raise ValueError("Unsupported neural network calibration")
    return tf.keras.models.load_model(path, compile=False)


def _predict(values, totals):
    return _load(totals)(values, training=False).numpy()


def predict(frame_ml, totals):
    return predict_batch(frame_ml, totals, "nn", _predict)


def nn_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
    print_predictions(predict(frame_ml, todays_games_uo), todays_games_uo, games,
                      home_team_odds, away_team_odds, kelly_criterion)
