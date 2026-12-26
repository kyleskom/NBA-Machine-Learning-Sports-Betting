"""Nested, expanding-season hyperparameter comparisons for two NBA markets."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize

from . import study
from .train import metrics, split
from .features import market_probability

# Price cap and threshold frozen before the later comparison. No tuning against
# the limited number of games with observed over/under payout prices.
EDGE, CAP = .02, 4.


def ridge(train, y, test, offset_train, offset_test, params, save=None):
    """L2-penalized correction to a fixed logit, including the intercept."""
    mean, scale = train.mean(0), train.std(0)
    scale[scale < 1e-8] = 1
    def transform(values):
        return np.column_stack([np.ones(len(values)), (values - mean) / scale])
    a = transform(train)
    penalty = params["penalty"]
    def objective(weights):
        z = offset_train + a @ weights
        loss = (np.logaddexp(0, z) - y * z).sum() + penalty * (weights @ weights) / 2
        return loss, a.T @ (expit(z) - y) + penalty * weights
    result = minimize(objective, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    if save:
        save.mkdir(exist_ok=True, parents=True)
        (save / "model.json").write_text(json.dumps(dict(mean=mean.tolist(), scale=scale.tolist(),
                                                        weights=result.x.tolist()), allow_nan=False))
    return expit(offset_test + transform(test) @ result.x)


def variants():
    from . import neural, trees
    for key, params in neural.CONFIGS.items():
        yield "neural", "nn-" + str(key), params, neural.predict_variant
    for key, params in trees.CONFIGS.items():
        yield params["family"], key, params, trees.predict_variant
    for value in (100, 500, 2000, 5000):
        yield "ridge", f"ridge-{value}", {"penalty": value}, ridge


def inputs(rows, x, task):
    if task == "moneyline":
        return rows["Home-Team-Win"].astype(float), x.market, rows.fair.notna()
    if task != "total":
        raise ValueError("Unknown market")
    return (rows.Score > rows.OU).astype(float), pd.Series(0., index=rows.index), rows.Score != rows.OU


def predict_fold(rows, features, labels, offsets, eligible, year, params, estimator, save=None):
    past, future = split(rows, year)
    past &= eligible
    future &= eligible
    if not (past.any() and future.any()):
        raise ValueError(f"No data for {year}")
    values = estimator(features[past].to_numpy(float), labels[past].to_numpy(float),
                       features[future].to_numpy(float), offsets[past].to_numpy(float),
                       offsets[future].to_numpy(float), params, save=save)
    if np.shape(values) != (int(future.sum()),) or not np.isfinite(values).all() or not (
            (np.asarray(values) >= 0) & (np.asarray(values) <= 1)).all():
        raise ValueError("Invalid model output")
    return pd.Series(values, index=features.index[future])


def tickets(rows, p, task):
    if task == "moneyline":
        return study.policy(rows, p, EDGE, CAP)
    # Model output is conditional on a non-push. Only score binary decisions on
    # settled non-push rows with both real, internally consistent payout prices.
    valid = np.array([np.isfinite(market_probability(a, b)) for a, b in
                      zip(rows.OverOdds, rows.UnderOdds, strict=True)], dtype=bool)
    valid &= (rows.Score != rows.OU).to_numpy()
    marked = rows.loc[valid].copy()
    marked["ML_Home"], marked["ML_Away"] = marked.OverOdds, marked.UnderOdds
    marked["Home-Team-Win"] = (marked.Score > marked.OU).astype(int)
    if marked.empty:
        return pd.DataFrame()
    ledger = study.policy(marked, p.loc[marked.index], EDGE, CAP)
    ledger["pick"] = ledger.pick.replace({"home": "over", "away": "under"})
    return ledger


def evaluate(rows, y, p, task, draws=0):
    fold = rows.loc[p.index]
    actual = y.loc[p.index]
    results = metrics(actual, p)
    bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    results["calibration_error"] = float((p - actual).groupby(bins, observed=True).sum().abs().sum() / len(p))
    ledger = tickets(fold, p, task)
    results["priced_games"] = len(ledger)
    if len(ledger):
        stats = study.summary(fold.loc[ledger.index], ledger, draws)
        stats.pop("games")
        results.update(stats)
    return results


def select(table, task, market_loss):
    """Rank strictly on development folds. No payout-based totals selection."""
    candidates = table.copy()
    if task == "moneyline":
        stable = candidates[(candidates.bets >= 100) & (candidates.log_loss <= market_loss + .002)]
        if len(stable):
            return stable.sort_values(["excluding_best_year", "log_loss", "key"],
                                      ascending=[False, True, True]).iloc[0]["key"]
    return candidates.sort_values(["log_loss", "key"]).iloc[0]["key"]


def search(rows, x, features, task, out, configs=None):
    """Log all validation variants, lock each family, then score future blocks."""
    out = Path(out) / task
    out.mkdir(parents=True, exist_ok=True)
    y, offset, eligible = inputs(rows, x, task)
    if not features.index.equals(rows.index) or not np.isfinite(features.to_numpy()).all():
        raise ValueError("Missing or misaligned model inputs")
    candidates = list(variants() if configs is None else configs)
    if len({v[1] for v in candidates}) != len(candidates):
        raise ValueError("Duplicate model key")
    table, annual, selected = [], [], {}
    val = rows.index[eligible & study.years_for(rows).isin(study.DEV)]
    baseline = metrics(y.loc[val], expit(offset.loc[val]))["log_loss"]
    for family, key, params, estimator in candidates:
        parts = []
        for year in study.DEV:
            p = predict_fold(rows, features, y, offset, eligible, year, params, estimator)
            annual.append(dict(family=family, key=key, year=year, **evaluate(rows, y, p, task)))
            parts.append(p)
        record = dict(family=family, key=key, params=json.dumps(params, sort_keys=True),
                      **evaluate(rows, y, pd.concat(parts), task))
        if task == "moneyline":
            record["excluding_best_year"] = record["units"] - max(
                r["units"] for r in annual if r["key"] == key)
        table.append(record)
        print(task, key, round(record["log_loss"], 6), flush=True)
    table = pd.DataFrame(table)
    for family, subset in table.groupby("family"):
        selected[family] = select(subset, task, baseline)
    table["selected"] = table.key.isin(selected.values())
    table.to_csv(out / "development.csv", index=False)
    pd.DataFrame(annual).to_csv(out / "development-seasons.csv", index=False)
    (out / "selection.json").write_text(json.dumps(selected, indent=2))
    forecasts = {}
    for family, key, params, estimator in candidates:
        if key != selected[family]:
            continue
        runs = []
        for year in study.TEST:
            dest = out / key / str(year)
            dest.mkdir(parents=True, exist_ok=True)
            p = predict_fold(rows, features, y, offset, eligible, year, params, estimator, dest)
            past, _ = split(rows, year)
            meta = dict(market=task, key=key, params=params, columns=list(features.columns),
                        offset="market logit" if task == "moneyline" else "zero",
                        train_end=rows.Date[past & eligible].max(), games=int((past & eligible).sum()))
            (dest / "inputs.json").write_text(json.dumps(meta, indent=2))
            runs.append(p)
        forecasts[family] = pd.concat(runs)
    pred = pd.DataFrame(forecasts)
    pred["equal blend"] = pred.mean(axis=1)
    pred["market" if task == "moneyline" else "coin"] = expit(offset.loc[pred.index])
    results = []
    for name, p in pred.items():
        for period in (*study.TEST, "pooled"):
            subset = p if period == "pooled" else p[study.years_for(rows.loc[p.index]) == period]
            results.append(dict(family=name, period=period, **evaluate(rows, y, subset, task, 5000)))
        tickets(rows.loc[p.index], p, task).join(rows[["Date","Home","Away","OU","ML_Home","ML_Away",
                                                      "OverOdds","UnderOdds","Score","Win_Margin"]]).to_csv(
            out / (name.replace(" ", "-") + "-prices.csv"), index=False)
    pd.DataFrame(results).to_csv(out / "evaluation.csv", index=False)
    rows.loc[pred.index, ["Date", "Home", "Away"]].assign(actual=y).join(pred).to_csv(
        out / "probabilities.csv", index=False)
    return pd.DataFrame(results)
