"""Paired experiments and local inference for player-aware XGBoost and Keras."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from src.Players.store import DB_PATH
from . import neural, player_form, rotation, study, trees, tuning
from .features import MONEY, REPORT, REPORT_TOTAL, TOTAL
from .injuries import inputs
from .train import FIRST_TEST, KEY, metrics, split

# Raw plus/minus fails reconciliation for some earlier box scores.
PLAYER = [c for c in rotation.COLUMNS[2:] if "plus_minus" not in c]
PLAYER += [c for group in player_form.SIDE.values() for c in group]
FAMILIES = ("xgb", "neural")


def columns(task):
    base, player, report = (MONEY, PLAYER, REPORT) if task == "moneyline" else (
        TOTAL, [c + "_sum" for c in PLAYER], REPORT_TOTAL)
    return {"base": base, "players": base + player, "injuries": base + player + report}


def history(games, path=DB_PATH, observed=None):
    form, _ = player_form.build_form(games, path, observed=observed)
    rotations, _ = rotation.build_rotation(games, path, observed=observed, totals=True)
    return pd.concat([form, rotations], axis=1)


def _select(rows, x, task, family, targets):
    """Choose once on the season before testing, with equal weight for base and expanded."""
    y, offset, eligible = targets
    scores = {}
    candidates = {key: (params, fit) for kind, key, params, fit in tuning.variants() if kind == family}
    schema = columns(task)
    for key, (params, fit) in candidates.items():
        losses = []
        for level in ("base", "injuries"):
            p = tuning.predict_fold(rows, x[schema[level]], y, offset, eligible,
                                    FIRST_TEST - 1, params, fit)
            losses.append(metrics(y.loc[p.index], p)["log_loss"])
        scores[key] = sum(losses) / len(losses)
    winner = min(scores, key=scores.get)
    return winner, *candidates[winner], scores


def _evaluate(rows, y, p, task, label):
    sample = rows.loc[p.index]
    result = label | metrics(y.loc[p.index], p)
    detail = sample[KEY + ["ML_Home", "ML_Away", "OU", "OverOdds", "UnderOdds"]].assign(
        **label, actual=y.loc[p.index], probability=p)
    # Match the live 2% paper rule. Missing totals prices stay ungraded.
    ledger = tuning.tickets(sample, p, task, cap=np.inf)
    result["priced_games"] = len(ledger)
    if len(ledger):
        detail = detail.join(ledger[["pick", "ev", "units"]].rename(columns={"pick": "side"}))
        stats = study.summary(sample.loc[ledger.index], ledger.assign(stressed=ledger.units), draws=5000)
        result.update(stats, games=len(sample), stressed=ledger.stressed.sum(),
                      capped=tuning.tickets(sample, p, task).units.sum())
    return result, detail


def _seeds(rows, matrix, targets, folds, params, fit, pooled, level):
    """Stress initialization without picking a seed on evaluation returns."""
    for seed in range(params["seed"], params["seed"] + 5):
        pred = pooled if seed == params["seed"] else pd.concat([
            tuning.predict_fold(rows, matrix, *targets, year, dict(params, seed=seed), fit)
            for year in folds])
        ledger = tuning.tickets(rows.loc[pred.index], pred, "moneyline", cap=np.inf)
        yield dict(seed=seed, features=level, bets=(ledger.pick != "pass").sum(), units=ledger.units.sum())


def compare(rows, through, out):
    if through.isoformat() < f"{FIRST_TEST}-09-30":
        raise ValueError("Fit cutoff must follow player model validation")
    rows = rows.sort_values(KEY).reset_index(drop=True)
    x = inputs(rows, rows).join(history(rows))
    train = rows.Date <= through.isoformat()
    source = rows.loc[train, KEY + ["Home-Team-Win", "Score"]].join(x.loc[train])
    digest = sha256(source.to_csv(index=False).encode()).hexdigest()
    manifest = dict(through=rows.Date[train].max(), data_sha256=digest, models={})
    results, predictions, sensitivity = [], [], []
    years = range(FIRST_TEST, int(rows.Date.max()[:4]) + 1)
    for task in ("moneyline", "total"):
        targets = tuning.inputs(rows, x, task)
        y, offset, eligible = targets
        use = train & eligible
        folds = [year for year in years if (split(rows, year)[1] & eligible).any()]
        if not folds:
            raise ValueError("No later games for player evaluation")
        for family in FAMILIES:
            key, params, fit, scores = _select(rows, x, task, family, targets)
            print(task, family, key, flush=True)
            for level, names in columns(task).items():
                label = dict(task=task, family=family, key=key, features=level)
                matrix = x[names]
                parts = [tuning.predict_fold(rows, matrix, *targets, year, params, fit) for year in folds]
                for year, p in zip(folds, parts, strict=True):
                    result, detail = _evaluate(rows, y, p, task, label)
                    results.append(dict(period=str(year), **result))
                    predictions.append(detail)
                pooled = pd.concat(parts)
                results.append(dict(period="all", **_evaluate(rows, y, pooled, task, label)[0]))
                if family == "neural" and task == "moneyline":
                    sensitivity.extend(_seeds(rows, matrix, targets, folds, params, fit, pooled, level))
            names = columns(task)["injuries"]
            values, base = x.loc[use, names].to_numpy(float), offset[use].to_numpy(float)
            dest = out / digest / family / task
            fit(values, y[use].to_numpy(), values[-8:], base, base[-8:], params, save=dest)
            manifest["models"].setdefault(family, {})[task] = dict(
                columns=names, key=key, validation_log_loss=scores, games=len(values))
    report = pd.DataFrame(results)
    report.to_csv(out / "evaluation.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "neural-seeds.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    (out / "models.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    summary = report[report.period == "all"]
    print(summary[["task", "family", "features", "games", "accuracy", "log_loss", "priced_games",
                   "bets", "wins", "units", "roi", "drawdown", "capped"]].to_string(index=False, na_rep="—"))


def predict(x, task, family, manifest, directory):
    if family not in FAMILIES or task not in ("moneyline", "total"):
        raise ValueError("Unknown player forecast")
    spec = manifest["models"][family][task]
    names = columns(task)["injuries"]
    if spec["columns"] != names:
        raise ValueError("Retrain player models after changing input columns")
    values = x[names].to_numpy(float)
    base = x.market.to_numpy(float) if task == "moneyline" else np.zeros(len(x))
    folder = directory / manifest["data_sha256"] / family / task
    if family == "xgb":
        return trees.predict_saved(values, base, folder)
    return neural.predict_saved(values, base, folder)
