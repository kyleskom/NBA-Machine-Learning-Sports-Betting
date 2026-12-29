"""XGBoost scoring with optional probability calibration."""

from functools import lru_cache

from src.Predict.artifacts import revision, select_model, validate_schema
from src.Predict.calibration import calibrated_scores, load_calibration
from src.Predict.results import legacy_games, predict_games, print_predictions
from src.Utils.features import ordered_inputs


@lru_cache(maxsize=4)
def _load(path, companion, totals, version):
    import xgboost as xgb

    model = xgb.Booster()
    model.load_model(path)
    validate_schema(path, "xgb", totals, model.num_features(), model.feature_names)
    calibration = load_calibration(path, companion) if companion else None
    return model, calibration


def probabilities(frame, totals, *, raw=False, data=None):
    import xgboost as xgb

    path = select_model("xgb", totals)
    companion = path.with_name(path.stem + "_calibration.pkl")
    version = revision(path, path.with_suffix(".features.txt"), companion)
    model, calibration = _load(path, None if raw else companion, totals, version)
    if data is None:
        data = ordered_inputs(frame, "xgb", totals)
    if callable(calibration):
        return calibration(data)
    scores = model.predict(xgb.DMatrix(data, feature_names=model.feature_names))
    return calibrated_scores(scores, calibration) if calibration else scores


def xgb_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
    """Compatibility entry point for existing scripts that supply separate lists."""
    matchups = legacy_games(games, todays_games_uo, home_team_odds, away_team_odds)

    def score(frame, totals):
        return probabilities(frame, totals, data=None if totals else data)

    results = predict_games(matchups, frame_ml, score)
    print_predictions(results, kelly_criterion)
    return results
