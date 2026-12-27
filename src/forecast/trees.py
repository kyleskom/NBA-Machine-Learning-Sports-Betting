"""Fixed-budget tree experiments with optional per-game baseline logits.

Moneyline uses the no-vig logit and totals use zero. XGBoost learns an additive
logit correction. ExtraTrees fits the binary outcome minus baseline probability.
Each fit only sees training labels. The caller owns fold and model selection.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit


def _boost(depth, rate, rounds, child, penalty, rows=1., features=1.):
    return dict(family="xgb", max_depth=depth, eta=rate, num_boost_round=rounds,
                min_child_weight=child, reg_lambda=penalty, subsample=rows,
                colsample_bytree=features, seed=42)


def _forest(depth, leaf, fraction, shrink):
    return dict(family="extra", max_depth=depth, min_samples_leaf=leaf,
                max_features=fraction, shrink=shrink, n_estimators=64, random_state=42)


# Fixed before scoring. Include the earlier shallow boosted control as xgb-2.
CONFIGS = {
    "xgb-1": _boost(1, .03, 40, 140, 200),
    "xgb-2": _boost(2, .04, 45, 80, 100),
    "xgb-3": _boost(2, .02, 40, 140, 300, .85, .65),
    "xgb-4": _boost(2, .05, 75, 50, 50, .8, .8),
    "xgb-5": _boost(3, .015, 55, 100, 200, .8, .6),
    "xgb-6": _boost(3, .04, 65, 40, 70, .85, .8),
    "xgb-7": _boost(4, .02, 65, 80, 150, .8, .6),
    "xgb-8": _boost(4, .04, 75, 30, 40, .75, .75),
    "extra-1": _forest(3, 180, .35, .35),
    "extra-2": _forest(4, 100, .5, .6),
    "extra-3": _forest(6, 60, .35, .4),
    "extra-4": _forest(7, 40, .6, .8),
}


def _inputs(x, offset):
    x = np.asarray(x, dtype=np.float32)
    offset = np.asarray(offset, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite features matrix")
    if offset.ndim == 0:
        offset = np.full(len(x), offset)
    if offset.shape != (len(x),) or not np.isfinite(offset).all():
        raise ValueError("Expected one finite logit per row")
    return x, offset


def _output(p, regression):
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("Invalid tree predictions")
    return p if regression else np.clip(p, 1e-7, 1 - 1e-7)


def _save_forest(model, path):
    # Store just numeric splits and leaf values. No Python object deserialization.
    trees = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        trees.append(dict(left=tree.children_left.tolist(), right=tree.children_right.tolist(),
                          feature=tree.feature.tolist(), threshold=tree.threshold.tolist(),
                          value=tree.value[:, 0, 0].tolist()))
    path.write_text(json.dumps(dict(columns=model.n_features_in_, trees=trees), allow_nan=False))


def _forest_prediction(path, test, depth):
    forest = json.loads(path.read_text())
    if test.shape[1] != forest["columns"] or not forest["trees"]:
        raise ValueError("Incompatible saved forest")
    total = np.zeros(len(test))
    for tree in forest["trees"]:
        feature, threshold, left, right, value = (
            np.asarray(tree[key]) for key in ("feature", "threshold", "left", "right", "value"))
        nodes = np.zeros(len(test), dtype=int)
        for _ in range(depth):
            active = np.flatnonzero(left[nodes] >= 0)
            if not len(active):
                break
            current = nodes[active]
            branch = test[active, feature[current]] <= threshold[current]
            nodes[active] = np.where(branch, left[current], right[current])
        if (left[nodes] >= 0).any():
            raise ValueError("Saved forest exceeds configured depth")
        total += value[nodes]
    return total / len(forest["trees"])


def predict_saved(test, offset_test, save, *, regression=False):
    """Reload a local research fit. Supply the original column order and new offsets."""
    test, offset_test = _inputs(test, offset_test)
    path = Path(save) / "model.json"
    params = json.loads((path.parent / "params.json").read_text())
    if params["family"] == "xgb":
        import xgboost as xgb

        model = xgb.Booster(params={"nthread": 1})
        model.load_model(path)
        if model.num_features() != test.shape[1]:
            raise ValueError("Incompatible saved booster")
        p = model.predict(xgb.DMatrix(test, base_margin=offset_test, nthread=1))
    elif params["family"] == "extra" and not regression:
        p = expit(offset_test) + params["shrink"] * _forest_prediction(path, test, params["max_depth"])
    else:
        raise ValueError("Unknown tree family")
    return _output(p, regression)


def predict_variant(train, y, test, offset_train, offset_test, params, save=None, *, regression=False):
    """Fit on a chronological training fold, predict on its next block and optionally persist."""
    train, offset_train = _inputs(train, offset_train)
    test, offset_test = _inputs(test, offset_test)
    if train.shape[1] != test.shape[1]:
        raise ValueError("Inconsistent feature count")
    y = np.asarray(y, dtype=float)
    if y.shape != (len(train),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite label per training row")
    if not regression and set(np.unique(y)) != {0, 1}:
        raise ValueError("Training requires binary labels with both classes")
    options = dict(params)
    family = options.pop("family")
    if family == "xgb":
        import xgboost as xgb

        data = xgb.DMatrix(train, label=y, base_margin=offset_train, nthread=1)
        rounds = options.pop("num_boost_round")
        objective = "reg:squarederror" if regression else "binary:logistic"
        model = xgb.train(dict(options, objective=objective, tree_method="hist", nthread=1),
                          data, num_boost_round=rounds)
        p = model.predict(xgb.DMatrix(test, base_margin=offset_test, nthread=1))
    elif family == "extra" and not regression:
        from sklearn.ensemble import ExtraTreesRegressor

        shrink = options.pop("shrink")
        model = ExtraTreesRegressor(**options, n_jobs=1)
        model.fit(train, y - expit(offset_train))
        p = expit(offset_test) + shrink * model.predict(test)
    else:
        raise ValueError("Unknown tree family")
    p = _output(p, regression)
    if save is not None:
        folder = Path(save)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "model.json"
        if family == "xgb":
            model.save_model(path)
        else:
            _save_forest(model, path)
        (folder / "params.json").write_text(json.dumps(params, indent=2, allow_nan=False) + "\n")
        replay = predict_saved(test, offset_test, folder, regression=regression)
        if not np.allclose(replay, p, rtol=0, atol=1e-7):
            raise ValueError("Saved tree predictions differ from training run")
    return p
