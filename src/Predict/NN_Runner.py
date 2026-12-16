import re
from pathlib import Path

from colorama import init, deinit
from src.Utils.keras_compat import keras, load_model
from src.Utils.features import NN_ML_FEATURES, NN_UO_FEATURES, select_features
from src.Predict.results import print_results, totals_frame

init()

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "Models"
LEGACY_MODEL_DIR = MODEL_DIR / "NN_Models"
ML_PATTERN = re.compile(r"Trained-Model-ML-(\d+(?:\.\d+)?)")
OU_PATTERN = re.compile(r"Trained-Model-OU-(\d+(?:\.\d+)?)")

_model = None
_ou_model = None


def _list_model_candidates(prefix):
    candidates = []
    for base in (MODEL_DIR, LEGACY_MODEL_DIR):
        if not base.exists():
            continue
        for path in base.glob(f"{prefix}*"):
            if path.is_dir():
                candidates.append(path)
                continue
            if path.suffix in {".keras", ".h5"}:
                candidates.append(path)
    return candidates


def _select_best_model(prefix, pattern):
    candidates = _list_model_candidates(prefix)
    if not candidates:
        raise FileNotFoundError(f"No model found for prefix {prefix} in {MODEL_DIR}")

    def score(path):
        match = pattern.search(path.name)
        accuracy = float(match.group(1)) if match else 0.0
        if not (0.0 <= accuracy <= 100.0):
            accuracy = 0.0
        return (accuracy, path.stat().st_mtime)

    return max(candidates, key=score)


def _load_legacy_keras(path):
    """Load a .keras file saved by Keras 2.14 on newer TF/Keras.

    Keras 2.14 stored weights under `_layer_checkpoint_dependencies/<layer>/vars/<i>`,
    which newer loaders no longer find. Rebuild the model from config.json and copy
    each layer's weights in by name.
    """
    import io
    import json
    import zipfile

    import h5py
    model_from_json = keras.models.model_from_json

    with zipfile.ZipFile(path) as z:
        config = z.read("config.json").decode()
        weights = z.read("model.weights.h5")
    model = model_from_json(config)
    with h5py.File(io.BytesIO(weights), "r") as h5:
        root = h5["_layer_checkpoint_dependencies"] if "_layer_checkpoint_dependencies" in h5 else h5["layers"]
        for layer in model.layers:
            if not layer.weights:
                continue
            vars_group = root[layer.name]["vars"]
            layer.set_weights([vars_group[str(i)][()] for i in range(len(vars_group))])
    return model


def _load_any(path):
    try:
        return load_model(str(path), compile=False)
    except Exception as e:
        print(f"Standard load failed ({type(e).__name__}); using legacy Keras 2.14 loader for {Path(path).name}")
        return _load_legacy_keras(path)


def _load_models():
    global _model, _ou_model
    if _model is None:
        ml_path = _select_best_model("Trained-Model-ML-", ML_PATTERN)
        _model = _load_any(ml_path)
    if _ou_model is None:
        ou_path = _select_best_model("Trained-Model-OU-", OU_PATTERN)
        _ou_model = _load_any(ou_path)


def nn_runner(data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, kelly_criterion):
    _load_models()

    try:
        features = select_features(frame_ml, NN_ML_FEATURES).to_numpy(dtype=float)
        probabilities = _model.predict(keras.utils.normalize(features, axis=1), verbose=0)
        frame_uo, positions = totals_frame(frame_ml, todays_games_uo)
        totals = {}
        if len(positions):
            features = select_features(frame_uo, NN_UO_FEATURES).to_numpy(dtype=float)
            predictions = _ou_model.predict(keras.utils.normalize(features, axis=1), verbose=0)
            totals = dict(zip(positions, predictions))
        print_results(games, probabilities, totals, todays_games_uo,
                      home_team_odds, away_team_odds, kelly_criterion)
        return probabilities
    finally:
        deinit()
