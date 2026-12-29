"""Walk-forward XGBoost training and optional probability calibration."""

import joblib
import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss

from src.paths import MODEL_DIR as MODELS
from .common import (
    DATASET_DB, available_path, command_data, folds, format_param, parser_for,
    prepare_frame, save_schema,
    split_train_calib, split_train_test,
)

DEFAULT_DATASET = "dataset_2012-26"
MODEL_DIR = MODELS / "XGBoost_Models"


def prepare_data(df, *, target):
    X, y, _ = prepare_frame(df, target, "xgb")
    return X.astype(float).to_numpy(), y


def compute_sample_weights(y, num_classes):
    counts = np.bincount(y, minlength=num_classes)
    total = len(y)
    class_weights = {
        cls: (total / (num_classes * count)) if count else 1.0
        for cls, count in enumerate(counts)
    }
    return np.array([class_weights[label] for label in y])


def sample_params(rng, seed, *, target):
    eta = 10 ** rng.uniform(np.log10(0.003), np.log10(0.3))
    params = {
        "max_depth": int(rng.integers(2, 13)),
        "eta": float(eta),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),
        "colsample_bylevel": float(rng.uniform(0.5, 1.0)),
        "colsample_bynode": float(rng.uniform(0.5, 1.0)),
        "min_child_weight": int(rng.integers(1, 21)),
        "gamma": float(rng.uniform(0.0, 10.0)),
        "max_delta_step": int(rng.integers(0, 11)),
        "max_bin": int(rng.integers(128, 1025)),
        "lambda": float(10 ** rng.uniform(np.log10(0.1), np.log10(10.0))),
        "alpha": float(10 ** rng.uniform(np.log10(0.01), np.log10(5.0))),
        "objective": "multi:softprob",
        "num_class": target.classes,
        "eval_metric": ["mlogloss", "merror"],
        "seed": seed,
        "tree_method": "hist",
    }
    return params, int(rng.integers(300, 2501))


def train_model(X_train, y_train, X_val, y_val, params, num_boost_round):
    weights = compute_sample_weights(y_train, num_classes=params["num_class"])
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=weights)
    dval = xgb.DMatrix(X_val, label=y_val)
    return xgb.train(
        params, dtrain, num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=60, verbose_eval=False,
    )


class BoosterWrapper(ClassifierMixin, BaseEstimator):
    """Importable adapter so a saved calibrator works outside the training process."""

    def __init__(self, booster, num_class):
        self.booster = booster
        self.num_class = num_class
        self.classes_ = np.arange(num_class)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return self.booster.predict(xgb.DMatrix(X))


def walk_forward_cv_loss(X, y, params, num_boost_round, n_splits, *, dates=None):
    labels = list(range(params["num_class"]))
    losses = []
    for train, val in folds(len(X), n_splits, dates):
        model = train_model(X[train], y[train], X[val], y[val], params, num_boost_round)
        probabilities = model.predict(xgb.DMatrix(X[val]))
        losses.append(log_loss(y[val], probabilities, labels=labels))
    return float(np.mean(losses)) if losses else None


def model_name(target, accuracy, params, rounds, *, pregame=False):
    tag = "UO" if target.totals else "ML"
    version = "_pregame_v1" if pregame else ""
    return (
        f"XGBoost_{accuracy * 100:.1f}%_{tag}"
        f"_md{params['max_depth']}"
        f"_eta{format_param(params['eta'])}"
        f"_sub{format_param(params['subsample'])}"
        f"_col{format_param(params['colsample_bytree'])}"
        f"_cbl{format_param(params['colsample_bylevel'])}"
        f"_cbn{format_param(params['colsample_bynode'])}"
        f"_mcw{params['min_child_weight']}"
        f"_g{format_param(params['gamma'])}"
        f"_mds{params['max_delta_step']}"
        f"_mb{params['max_bin']}"
        f"_l{format_param(params['lambda'])}"
        f"_a{format_param(params['alpha'])}"
        f"_nb{rounds}{version}.json"
    )


def train(frame, target, args, model_dir):
    features, y, dates = prepare_frame(frame, target, "xgb")
    X = features.to_numpy(dtype=float)
    X_dev, y_dev, X_test, y_test = split_train_test(X, y, dates=dates)
    dev_dates = dates[:len(X_dev)] if dates is not None else None
    rng = np.random.default_rng(args.seed)
    best_loss, best_params, best_rounds = np.inf, None, None
    for trial in range(1, args.trials + 1):
        params, rounds = sample_params(rng, seed=args.seed + trial, target=target)
        val_loss = walk_forward_cv_loss(X_dev, y_dev, params, rounds, args.splits, dates=dev_dates)
        if val_loss is None:
            continue
        if val_loss < best_loss:
            best_loss, best_params, best_rounds = val_loss, params, rounds
        print(f"Trial {trial}/{args.trials}: val log loss {val_loss:.4f}")

    if best_params is None:
        print("No valid parameter set found.")
        return

    X_train, y_train, X_calib, y_calib = split_train_calib(X_dev, y_dev, dates=dev_dates)
    model = train_model(X_train, y_train, X_calib, y_calib, best_params, best_rounds)
    calibrator = None
    if args.calibration == "none":
        probabilities = model.predict(xgb.DMatrix(X_test))
    else:
        calibrator = CalibratedClassifierCV(
            BoosterWrapper(model, target.classes), method=args.calibration, cv="prefit"
        )
        calibrator.fit(X_calib, y_calib)
        probabilities = calibrator.predict_proba(X_test)

    accuracy = accuracy_score(y_test, probabilities.argmax(axis=1))
    test_loss = log_loss(y_test, probabilities, labels=list(range(target.classes)))
    print(f"Best val log loss: {best_loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test log loss: {test_loss:.4f}")

    model_dir.mkdir(parents=True, exist_ok=True)
    name = model_name(target, accuracy, best_params, best_rounds, pregame=dates is not None)
    path = available_path(model_dir / name)
    model.save_model(str(path))
    save_schema(path, features.columns)
    print(f"Saved model: {path}")
    if calibrator is not None:
        calibration_path = path.with_name(f"{path.stem}_calibration.pkl")
        joblib.dump(calibrator, calibration_path)
        print(f"Saved calibration: {calibration_path}")
    return path


def main(target, argv=None, *, db=DATASET_DB, model_dir=MODEL_DIR):
    parser = parser_for(
        f"Train XGBoost {target.name} model with walk-forward CV.",
        dataset=DEFAULT_DATASET, model_dir=model_dir, trials=100,
    )
    args = parser.parse_args(argv)
    frame = command_data(parser, args, db)
    if not frame.empty:
        return train(frame, target, args, args.model_dir)
