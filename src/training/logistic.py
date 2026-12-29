"""Walk-forward logistic regression baseline for moneyline and totals."""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import (
    DATASET_DB, boundary, command_data, folds, parser_for, prepare_frame,
    split_train_calib, split_train_test,
)

DEFAULT_DATASET = "dataset_2012-26_new"
FALLBACK_DATASET = "dataset_2012-26"


def prepare_data(df, *, target):
    """Compatibility helper. Training fits its own imputer inside each fold."""
    X, y, _ = prepare_frame(df, target, "logistic")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median(numeric_only=True)).fillna(0), y


def split_time_series(X, y, val_size=0.1, test_size=0.1):
    """Preserve the original four-value helper for callers of the old scripts."""
    start = boundary(len(X), 1 - val_size - test_size)
    end = boundary(len(X), 1 - test_size)
    return X.iloc[:start], X.iloc[end:], y[:start], y[end:]


def build_model(target, C, penalty):
    solver = "lbfgs"
    if penalty == "l1":
        solver = "saga" if target.totals else "liblinear"
    classifier = LogisticRegression(
        max_iter=4000 if target.totals else 3000,
        class_weight="balanced",
        C=C,
        penalty=penalty,
        solver=solver,
        multi_class="multinomial" if target.totals else "auto",
    )
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        classifier,
    )


def train(frame, target, args):
    X, y, dates = prepare_frame(frame, target, "logistic")
    X = X.replace([np.inf, -np.inf], np.nan)
    X_dev, y_dev, X_test, y_test = split_train_test(X, y, dates=dates)
    dev_dates = dates[:len(X_dev)] if dates is not None else None
    windows = list(folds(len(X_dev), args.splits, dev_dates))
    labels = list(range(target.classes))

    rng = np.random.default_rng(args.seed)
    best_loss, best_params = np.inf, None
    for trial in range(1, args.trials + 1):
        params = {
            "C": float(10 ** rng.uniform(np.log10(0.01), np.log10(10.0))),
            "penalty": rng.choice(["l2", "l1"]),
        }
        model = build_model(target, **params)
        losses = []
        for train_idx, val_idx in windows:
            model.fit(X_dev.iloc[train_idx], y_dev[train_idx])
            probabilities = model.predict_proba(X_dev.iloc[val_idx])
            losses.append(log_loss(y_dev[val_idx], probabilities, labels=labels))
        val_loss = float(np.mean(losses))
        print(f"Trial {trial}/{args.trials}: val log loss {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best_params = val_loss, params

    if best_params is None:
        print("No valid model trained.")
        return

    X_train, y_train, X_calib, y_calib = split_train_calib(X_dev, y_dev, dates=dev_dates)
    model = build_model(target, **best_params)
    model.fit(X_train, y_train)
    if args.calibration != "none":
        model = CalibratedClassifierCV(model, method=args.calibration, cv="prefit")
        model.fit(X_calib, y_calib)

    y_pred = model.predict(X_test)
    loss = log_loss(y_test, model.predict_proba(X_test), labels=labels)
    print(f"Best val log loss: {best_loss:.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Test log loss: {loss:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred))


def main(target, argv=None, *, db=DATASET_DB):
    parser = parser_for(f"Train logistic regression {target.name} model.", dataset=None, trials=50)
    args = parser.parse_args(argv)
    frame = command_data(parser, args, db, default=DEFAULT_DATASET, fallback=FALLBACK_DATASET)
    if not frame.empty:
        train(frame, target, args)
