"""Batch inference for the pinned legacy team models."""
from functools import lru_cache

from src.Utils.legacy_models import calibrate, selected_model
from src.Utils.legacy_predictions import predict_batch, print_predictions


class TeamRunner:
    def __init__(self, family):
        self.family = family

    @lru_cache(maxsize=4)  # Two tasks per family. Import only the requested runtime.
    def _load(self, totals):
        path, calibration = selected_model(self.family, totals)
        if self.family == "nn":
            import tensorflow as tf
            if calibration != "none":
                raise ValueError("Unsupported neural network calibration")
            model = tf.keras.models.load_model(path, compile=False)
        else:
            import xgboost as xgb
            model = xgb.Booster()
            model.load_model(path)
        return model, calibration

    def _predict(self, values, totals):
        model, calibration = self._load(totals)
        if self.family == "nn":
            return model(values, training=False).numpy()
        return calibrate(model.inplace_predict(values), calibration)

    def predict(self, frame_ml, totals):
        return predict_batch(frame_ml, totals, self.family, self._predict)

    def run(self, data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
        print_predictions(self.predict(frame_ml, todays_games_uo), todays_games_uo, games,
                          home_team_odds, away_team_odds, kelly_criterion)
