"""Equal-weight probability ensembles and chronological calibration."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from src.markets.movement import COLUMNS as MOVEMENT
from . import study, tuning
from .train import FIRST_TEST, split

MEMBERS = 5


def fit_calibration(probabilities, labels):
    """Shrink Platt intercept and slope toward the identity on a short archive."""
    p, y = np.asarray(probabilities), np.asarray(labels)
    if p.ndim != 1 or p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid calibration inputs")
    if set(np.unique(y)) != {0., 1.}:
        raise ValueError("Calibration requires both outcomes")
    z = logit(np.clip(p, 1e-7, 1 - 1e-7))
    design = np.column_stack([np.ones(len(z)), z])

    def loss(delta):
        logits = z + design @ delta
        error = (np.logaddexp(0, logits) - y * logits).sum()
        return error + 250 * (delta @ delta), design.T @ (expit(logits) - y) + 500 * delta

    fit = minimize(loss, [0., 0.], jac=True, bounds=[(None, None), (-1., None)])
    if not fit.success:
        raise ValueError(fit.message)
    return dict(intercept=float(fit.x[0]), slope=float(1 + fit.x[1]), games=len(y))


def calibrated(probabilities, mapping):
    z = logit(np.clip(probabilities, 1e-7, 1 - 1e-7))
    return expit(mapping["intercept"] + mapping["slope"] * z)


def calibration_before(rows, labels, predictions, through):
    # The calibration sample contains only prior out-of-fold estimates, never
    # in-sample scores from a model that trained on the corresponding label.
    dates = rows.Date.loc[predictions.index]
    keep = dates <= through
    mapping = fit_calibration(predictions[keep], labels.loc[predictions.index[keep]])
    return dict(mapping, through=dates[keep].max())


def walk_forward(rows, labels, predictions, folds):
    parts, mappings = [], {}
    for year in folds:
        mapping = calibration_before(rows, labels, predictions, f"{year}-09-30")
        mappings[str(year)] = mapping
        held = predictions[split(rows.loc[predictions.index], year)[1]]
        parts.append(pd.Series(calibrated(held, mapping), index=held.index))
    return pd.concat(parts), mappings


def supported(matrix, past, optional=MOVEMENT):
    """No extra model dimensions for prices that never varied in training."""
    return [name for name in matrix if name not in optional or matrix.loc[past, name].nunique() > 1]


def member_predictions(rows, matrix, targets, folds, params, estimator, *, optional=MOVEMENT,
                       validation_year=FIRST_TEST - 1, count=MEMBERS):
    """One validation block for calibration followed by the actual test blocks."""
    schemas = {year: supported(matrix, split(rows, year)[0] & targets[2], optional)
               for year in [validation_year, *folds]}
    members = {}
    for seed in range(params["seed"], params["seed"] + count):
        members[seed] = pd.concat([
            tuning.predict_fold(rows, matrix[names], *targets, year, dict(params, seed=seed), estimator)
            for year, names in schemas.items()])
    return pd.DataFrame(members)


def save_members(matrix, labels, offsets, params, estimator, directory, seeds):
    values = matrix.to_numpy(float)
    base = offsets.to_numpy(float)
    for seed in seeds:
        estimator(values, labels.to_numpy(), values[-8:], base, base[-8:], dict(params, seed=seed),
                  save=directory / str(seed))


def stability(rows, y, members, folds, label):
    """Refit calibration after leaving out each member, with the original rule."""
    for seed in members:
        remaining = members.drop(columns=seed).mean(axis=1)
        p, _ = walk_forward(rows, y, remaining, folds)
        sample = rows.loc[p.index]
        ledger = tuning.tickets(sample, p, "moneyline", cap=np.inf)
        yield dict(**label, omitted_seed=seed, bets=(ledger.pick != "pass").sum(),
                   units=ledger.units.sum(), capped=tuning.tickets(sample, p, "moneyline").units.sum())


def return_trial(rows, matrix, targets, family, folds, out):
    """Independent research control. Rank earlier paper returns, never test-season profit."""
    # Use the existing +400 cap and payout haircut. Exclude configurations
    # without enough earlier bets to estimate a day-clustered interval.
    records, candidates = [], {}
    for kind, key, params, fit in tuning.variants():
        if family != kind:
            continue
        pred = member_predictions(rows, matrix, targets, [], params, fit).mean(axis=1)
        validation = rows.loc[pred.index]
        ledger = tuning.tickets(validation, pred, "moneyline")
        stats = study.summary(validation, ledger, draws=5000)
        candidates[key] = params, fit
        records.append({"key": key, "low": None, **stats})
    ranking = pd.DataFrame(records).sort_values(["low", "key"], ascending=[False, True])
    qualified = ranking[(ranking.bets >= 25) & ranking.low.notna()]
    key = None if qualified.empty else qualified.key.iloc[0]
    ranking["selected"] = ranking.key == key
    ranking.to_csv(out / f"{family}-return-validation.csv", index=False)
    if key is None:
        return None
    members = member_predictions(rows, matrix, targets, folds, *candidates[key])
    return key, members
