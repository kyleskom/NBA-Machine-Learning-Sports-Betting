import re
from pathlib import Path

import joblib
import xgboost as xgb
from colorama import init, deinit
from src.Predict.results import print_results, totals_frame
from src.Utils.gpu import xgb_device
from src.Utils.features import XGB_ML_FEATURES, XGB_UO_FEATURES, select_features


init()

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "Models" / "XGBoost_Models"
ACCURACY_PATTERN = re.compile(r"XGBoost_(\d+(?:\.\d+)?)%_")

xgb_ml = None
xgb_uo = None
xgb_ml_calibrator = None
xgb_uo_calibrator = None


def _select_model_path(kind):
    candidates = list(MODEL_DIR.glob(f"*{kind}*.json"))
    if not candidates:
        raise FileNotFoundError(f"No XGBoost {kind} model found in {MODEL_DIR}")

    def score(path):
        match = ACCURACY_PATTERN.search(path.name)
        accuracy = float(match.group(1)) if match else 0.0
        return (path.stat().st_mtime, accuracy)

    return max(candidates, key=score)


def _load_calibrator(model_path):
    calibration_path = model_path.with_name(f"{model_path.stem}_calibration.pkl")
    if not calibration_path.exists():
        return None
    try:
        import src.Utils.xgb_calibration  # noqa: F401  (makes BoosterWrapper importable for unpickling)
        return joblib.load(calibration_path)
    except Exception as exc:
        print(f"WARNING: could not load calibrator {calibration_path.name} ({type(exc).__name__}: {exc}); using raw model probabilities")
        return None


def _load_models():
    global xgb_ml, xgb_uo, xgb_ml_calibrator, xgb_uo_calibrator
    if xgb_ml is None:
        ml_path = _select_model_path("ML")
        xgb_ml = xgb.Booster()
        xgb_ml.load_model(str(ml_path))
        xgb_ml.set_param({'device': xgb_device()})
        xgb_ml_calibrator = _load_calibrator(ml_path)
    if xgb_uo is None:
        uo_path = _select_model_path("UO")
        xgb_uo = xgb.Booster()
        xgb_uo.load_model(str(uo_path))
        xgb_uo.set_param({'device': xgb_device()})
        xgb_uo_calibrator = _load_calibrator(uo_path)


def _predict_probs(model, data, calibrator=None):
    if calibrator is not None:
        return calibrator.predict_proba(data)
    return model.predict(xgb.DMatrix(data))


def xgb_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
    _load_models()

    try:
        probabilities = _predict_probs(
            xgb_ml, select_features(frame_ml, XGB_ML_FEATURES).to_numpy(dtype=float),
            xgb_ml_calibrator,
        )
        frame_uo, positions = totals_frame(frame_ml, todays_games_uo)
        totals = {}
        if len(positions):
            predictions = _predict_probs(
                xgb_uo, select_features(frame_uo, XGB_UO_FEATURES).to_numpy(dtype=float),
                xgb_uo_calibrator,
            )
            totals = dict(zip(positions, predictions))
        print_results(games, probabilities, totals, todays_games_uo,
                      home_team_odds, away_team_odds, kelly_criterion)
        return probabilities
    finally:
        deinit()
