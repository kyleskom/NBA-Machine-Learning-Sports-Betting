"""Shared training path for team-only experiments. Never auto-promote a trial."""
import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.Utils.legacy_models import MODELS, calibrate, matrix, model_record


def load_data(table, family, totals, db=ROOT / "Data" / "dataset.sqlite"):
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            raise ValueError(f"Missing table {table}. Run Create_Games first.")
        frame = pd.read_sql_query('SELECT * FROM "' + table.replace('"', '""') + '"', connection)
    if "SnapshotDate" not in frame:
        raise ValueError("Pregame SnapshotDate required. Rebuild with Create_Games.")
    frame["Date"] = pd.to_datetime(frame["Date"]).dt.normalize()
    if not (pd.to_datetime(frame["SnapshotDate"]).dt.normalize() < frame["Date"]).all():
        raise ValueError("Snapshots must precede the game date")
    frame.sort_values("Date", kind="stable", inplace=True)
    target = frame["OU-Cover" if totals else "Home-Team-Win"]
    if not target.isin(range(3 if totals else 2)).all():
        raise ValueError("Invalid training labels")
    return matrix(frame, family, totals), target.to_numpy(dtype=int), frame["Date"].to_numpy()


def cut(dates, fraction):
    """Split on a calendar-day boundary, including when games share a date."""
    if not 0 < fraction < 1 or len(dates) == 0:
        raise ValueError("Expected nonempty data and split fraction in (0, 1)")
    boundary = min(len(dates) - 1, int(len(dates) * (1 - fraction)))
    index = dates.searchsorted(dates[boundary])
    if not index:
        raise ValueError("Not enough distinct game dates")
    return index


def folds(dates, splits):
    unique = np.unique(dates)
    for _, validation in TimeSeriesSplit(n_splits=splits).split(unique):
        start = dates.searchsorted(unique[validation[0]])
        end = dates.searchsorted(unique[validation[-1]], side="right")
        yield slice(0, start), slice(start, end)


class BoosterEstimator(ClassifierMixin, BaseEstimator):
    """Only used in memory to fit sklearn probability calibration."""
    def __init__(self, booster, classes):
        self.booster = booster
        self.classes = classes
        self.classes_ = np.arange(classes)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(X))


def export_calibration(model):
    maps = model.calibrated_classifiers_[0].calibrators
    if model.method == "sigmoid":
        return [dict(a=m.a_, b=m.b_) for m in maps]
    return [dict(x=m.X_thresholds_.tolist(), y=m.y_thresholds_.tolist()) for m in maps]


def candidate(family, seed, classes):
    rng = np.random.default_rng(seed)
    if family == "logistic":
        return dict(C=10 ** rng.uniform(-3, 1), random_state=seed, max_iter=3000)
    return dict(
        max_depth=int(rng.integers(2, 7)), eta=10 ** rng.uniform(-2, -0.6),
        subsample=rng.uniform(0.65, 1), colsample_bytree=rng.uniform(0.5, 1),
        min_child_weight=int(rng.integers(1, 21)), reg_lambda=10 ** rng.uniform(-1, 2),
        objective="multi:softprob", num_class=classes, eval_metric="mlogloss",
        seed=seed, tree_method="hist", nthread=4,
    )


def fit(family, params, X, y, dates):
    if family == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(**params)).fit(X, y)

    import xgboost as xgb
    # Early stopping sees neither the fold being scored nor calibration data.
    stop = cut(dates, 0.1)
    train = xgb.DMatrix(X[:stop], label=y[:stop])
    validation = xgb.DMatrix(X[stop:], label=y[stop:])
    booster = xgb.train(params, train, num_boost_round=1000, evals=[(validation, "stop")],
                        early_stopping_rounds=40, verbose_eval=False)
    return BoosterEstimator(booster[:booster.best_iteration + 1], params["num_class"])


def train_tabular(args, family, classes, X, y, dates, test):
    end = cut(dates[:test], 0.1) if args.calibration != "none" else test
    scores = []
    for trial in range(args.trials):
        params = candidate(family, args.seed + trial, classes)
        losses = []
        for train, valid in folds(dates[:end], args.splits):
            model = fit(family, params, X[train], y[train], dates[train])
            losses.append(log_loss(y[valid], model.predict_proba(X[valid]), labels=range(classes)))
        scores.append((float(np.mean(losses)), params))
        print(f"Trial {trial + 1}: validation log loss {scores[-1][0]:.5f}")

    loss, params = min(scores, key=lambda pair: pair[0])
    if not np.isfinite(loss):
        raise ValueError("Invalid validation loss")
    model = fit(family, params, X[:end], y[:end], dates[:end])
    calibration = "none"
    if end < test:
        if len(np.unique(y[end:test])) != classes:
            raise ValueError("Calibration window must contain examples of each class")
        calibrated = CalibratedClassifierCV(model, method=args.calibration, cv="prefit")
        calibrated.fit(X[end:test], y[end:test])
        if family == "logistic":
            model = calibrated
        else:
            calibration = export_calibration(calibrated)
    probs = calibrate(model.predict_proba(X[test:]), calibration)
    return model, probs, calibration


def train_nn(args, classes, X, y, dates, test):
    import tensorflow as tf

    end = cut(dates, args.test_size + args.val_size)
    if end >= test or args.val_size <= 0:
        raise ValueError("Expected distinct training, validation and test dates")
    rng = np.random.default_rng(args.seed)
    best, best_loss = None, np.inf
    for trial in range(args.trials):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed + trial)
        inputs = tf.keras.Input(shape=(X.shape[1],))
        layer = inputs
        width = int(rng.choice([32, 64, 128]))
        dropout = rng.uniform(0.05, 0.4)
        for depth in range(int(rng.integers(1, 4))):
            layer = tf.keras.layers.Dense(width // 2**depth, activation="relu")(layer)
            layer = tf.keras.layers.Dropout(dropout)(layer)
        output = tf.keras.layers.Dense(classes, activation="softmax")(layer)
        model = tf.keras.Model(inputs, output)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=10 ** rng.uniform(-4, -2.3)),
                      loss="sparse_categorical_crossentropy")
        stopping = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
        model.fit(X[:end], y[:end], validation_data=(X[end:test], y[end:test]),
                  epochs=100, batch_size=128, callbacks=[stopping], verbose=0)
        # TF 2.14 restores only when stopping early. Rank actual retained weights.
        loss = model.evaluate(X[end:test], y[end:test], verbose=0)
        print(f"Trial {trial + 1}: validation log loss {loss:.5f}")
        if loss < best_loss:
            best, best_loss = model, loss
    if best is None:
        raise ValueError("No valid neural model")
    return best, best(X[test:], training=False).numpy(), "none"


def main(family, totals):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset_pregame")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.1)
    if family == "nn":
        parser.add_argument("--val-size", type=float, default=0.1)
    else:
        parser.add_argument("--splits", type=int, default=5)
        parser.add_argument("--calibration", default="sigmoid", choices=["sigmoid", "isotonic", "none"])
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    X, y, dates = load_data(args.dataset, family, totals)
    test = cut(dates, args.test_size)
    classes = 3 if totals else 2
    if family == "nn":
        model, probs, calibration = train_nn(args, classes, X, y, dates, test)
    else:
        model, probs, calibration = train_tabular(args, family, classes, X, y, dates, test)

    print(f"Test games: {len(probs)} starting {dates[test].astype('datetime64[D]')}")
    print(f"Test accuracy: {accuracy_score(y[test:], np.argmax(probs, axis=1)):.5f}")
    print(f"Test log loss: {log_loss(y[test:], probs, labels=range(classes)):.5f}")
    if family == "logistic":
        return  # evaluation baseline only

    key = family + ("_uo" if totals else "_ml")
    base = MODELS / "candidates" / f"{key}_{uuid4().hex}"
    base.parent.mkdir(parents=True, exist_ok=True)
    if family == "nn":
        path = base.with_suffix(".keras")
        model.save(path)
    else:
        path = base.with_suffix(".json")
        model.booster.save_model(path)
    metadata = base.with_suffix(".metadata.json")
    metadata.write_text(json.dumps({key: model_record(path, family, totals, calibration)},
                                   indent=2, allow_nan=False) + "\n")
    print(f"Saved candidate (not promoted): {metadata}")


if __name__ == "__main__":
    raise SystemExit("Use a model-specific training script.")
