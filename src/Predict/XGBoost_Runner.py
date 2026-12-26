from functools import lru_cache

import xgboost as xgb

from src.Utils.legacy_models import calibrate, selected_model
from src.Utils.legacy_predictions import predict_batch, print_predictions


@lru_cache(maxsize=2)
def _load(totals):
    path, calibration = selected_model("xgb", totals)
    booster = xgb.Booster()
    booster.load_model(path)
    return booster, calibration


def _predict(values, totals):
    booster, calibration = _load(totals)
    return calibrate(booster.predict(xgb.DMatrix(values)), calibration)


def predict(frame_ml, totals):
    return predict_batch(frame_ml, totals, "xgb", _predict)


def xgb_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
    print_predictions(predict(frame_ml, todays_games_uo), todays_games_uo, games,
                      home_team_odds, away_team_odds, kelly_criterion)
