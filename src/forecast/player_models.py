"""Paired experiments and local inference for player-aware XGBoost and Keras."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from src.Players.store import DB_PATH
from src.markets.movement import COLUMNS as MOVEMENT, build_movement
from . import ensemble, margins, neural, player_form, player_impact, rotation, study, trees, tuning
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
    impact = [c if task == "moneyline" else c + "_sum" for c in player_impact.TWO_WAY]
    return {"base": base, "players": base + player, "injuries": base + player + report,
            "impact": base + player + report + impact}


def history(games, path=DB_PATH, observed=None, *, rounded_transfers=True):
    form, _ = player_form.build_form(games, path, observed=observed)
    rotations, _ = rotation.build_rotation(games, path, observed=observed, totals=True,
                                           rounded_transfers=rounded_transfers)
    ratings = player_impact.build_two_way(games, path, observed)
    movement = build_movement(games if observed is None else games.assign(observed=observed))
    return pd.concat([form, rotations, ratings, movement], axis=1)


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
    result = label | tuning.probability_scores(y.loc[p.index], p)
    detail = sample[KEY + ["ML_Home", "ML_Away", "OU", "OverOdds", "UnderOdds"]].assign(
        **label, actual=y.loc[p.index], probability=p)
    # Match the live 2% paper rule. Missing totals prices stay ungraded.
    ledger = tuning.tickets(sample, p, task, cap=np.inf)
    result["priced_games"] = len(ledger)
    if len(ledger):
        detail = detail.join(ledger[["pick", "ev", "units"]].rename(columns={"pick": "side"}))
        stats = study.summary(sample.loc[ledger.index], ledger.assign(stressed=ledger.units), draws=5000)
        capped = tuning.tickets(sample, p, task)
        result.update(stats, games=len(sample), stressed=ledger.stressed.sum(),
                      capped=capped.units.sum(), capped_bets=int((capped.pick != "pass").sum()),
                      capped_stressed=capped.stressed.sum())
    return result, detail


def _seeds(rows, matrix, targets, folds, params, fit, pooled, level):
    """Stress initialization without picking a seed on evaluation returns."""
    for seed in range(params["seed"], params["seed"] + ensemble.MEMBERS):
        pred = pooled if seed == params["seed"] else pd.concat([
            tuning.predict_fold(rows, matrix, *targets, year, dict(params, seed=seed), fit)
            for year in folds])
        ledger = tuning.tickets(rows.loc[pred.index], pred, "moneyline", cap=np.inf)
        yield dict(seed=seed, features=level, bets=(ledger.pick != "pass").sum(), units=ledger.units.sum())


def _record(rows, y, p, label, results, predictions):
    years = study.years_for(rows.loc[p.index])
    for year, part in p.groupby(years):
        result, detail = _evaluate(rows, y, part, label["task"], label)
        results.append(dict(period=str(year), **result))
        predictions.append(detail)
    pooled, _ = _evaluate(rows, y, p, label["task"], label)
    results.append(dict(period="all", **pooled))


def _fit_ensemble(rows, matrix, targets, folds, use, params, fit, dest):
    y, offset, _ = targets
    members = ensemble.member_predictions(rows, matrix, targets, folds, params, fit)
    mean = members.mean(axis=1)
    held = rows.loc[mean.index, "Date"] >= f"{FIRST_TEST}-10-01"
    adjusted, calibration = ensemble.walk_forward(rows, y, mean, folds)
    names = ensemble.supported(matrix, use)
    seeds = list(members.columns)
    ensemble.save_members(matrix.loc[use, names], y[use], offset[use], params, fit, dest, seeds)
    spec = dict(columns=names, seeds=seeds, games=int(use.sum()), calibration_folds=calibration,
                calibration=ensemble.calibration_before(rows, y, mean, rows.Date[use].max()))
    estimates = dict(impact=members.iloc[:, 0][held], ensemble=mean[held], calibrated=adjusted)
    return spec, estimates, members


def compare(rows, through, out):
    if through.isoformat() < f"{FIRST_TEST}-09-30":
        raise ValueError("Fit cutoff must follow player model validation")
    out.mkdir(exist_ok=True, parents=True)
    rows, audit, _ = study.reconcile(rows.sort_values(KEY).reset_index(drop=True), DB_PATH)
    audit.to_csv(out / "score-audit.csv", index=False)
    x = inputs(rows, rows).join(history(rows))
    rows[KEY + ["cutoff"]].join(x[MOVEMENT]).to_csv(out / "movement.csv", index=False)
    train = rows.Date <= through.isoformat()
    source = rows.loc[train, KEY + ["Home-Team-Win", "Score", "Win_Margin"]].join(x.loc[train])
    digest = sha256(source.to_csv(index=False).encode()).hexdigest()
    manifest = dict(through=rows.Date[train].max(), data_sha256=digest, models={}, rounded_transfers=True)
    results, predictions, sensitivity, stability = [], [], [], []
    years = range(FIRST_TEST, int(rows.Date.max()[:4]) + 1)
    for task in ("moneyline", "total"):
        targets = tuning.inputs(rows, x, task)
        y, _, eligible = targets
        use = train & eligible
        folds = [year for year in years if (split(rows, year)[1] & eligible).any()]
        if not folds:
            raise ValueError("No later games for player evaluation")
        for family in FAMILIES:
            key, params, fit, scores = _select(rows, x, task, family, targets)
            label = dict(task=task, family=family, key=key)
            print(task, family, key, flush=True)
            for level in ("base", "players", "injuries"):
                matrix = x[columns(task)[level]]
                pooled = pd.concat([tuning.predict_fold(rows, matrix, *targets, year, params, fit)
                                    for year in folds])
                _record(rows, y, pooled, dict(label, features=level), results, predictions)
                if family == "neural" and task == "moneyline":
                    sensitivity.extend(_seeds(rows, matrix, targets, folds, params, fit, pooled, level))
            expanded = x[columns(task)["impact"] + MOVEMENT]
            spec, estimates, members = _fit_ensemble(rows, expanded, targets, folds, use, params, fit,
                                                      out / digest / family / task)
            manifest["models"].setdefault(family, {})[task] = dict(spec, key=key, validation_log_loss=scores)
            for level, probabilities in estimates.items():
                _record(rows, y, probabilities, dict(label, features=level), results, predictions)
            if task == "moneyline":
                stability.extend(ensemble.stability(rows, y, members, folds, dict(label, features="calibrated")))
                trial = ensemble.return_trial(rows, expanded, targets, family, folds, out)
                if trial is not None:
                    key, members = trial
                    label = dict(label, key=key, features="return_trial")
                    p, _ = ensemble.walk_forward(rows, y, members.mean(axis=1), folds)
                    _record(rows, y, p, label, results, predictions)
                    stability.extend(ensemble.stability(rows, y, members, folds, label))
    report = pd.DataFrame(results)
    report.to_csv(out / "evaluation.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "neural-seeds.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "ensemble-stability.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    summary = report[report.period == "all"]
    print(summary[["task", "family", "features", "games", "accuracy", "log_loss", "priced_games",
                   "bets", "wins", "units", "roi", "drawdown", "capped"]].to_string(index=False, na_rep="—"))
    margins.compare(rows, x, through, out, manifest, columns("moneyline")["impact"])
    (out / "models.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def predict(x, task, family, manifest, directory):
    if family not in FAMILIES or task not in ("moneyline", "total"):
        raise ValueError("Unknown player forecast")
    spec = manifest["models"][family][task]
    schema = columns(task)
    names = spec["columns"]
    expected = schema["injuries"]
    if "seeds" in spec:
        expected = schema["impact"] + [c for c in MOVEMENT if c in names]
    if names != expected:
        raise ValueError("Retrain player models after changing input columns")
    values = x[names].to_numpy(float)
    base = x.market.to_numpy(float) if task == "moneyline" else np.zeros(len(x))
    folder = directory / manifest["data_sha256"] / family / task
    load = trees.predict_saved if family == "xgb" else neural.predict_saved
    if "seeds" not in spec:
        return load(values, base, folder)
    raw = np.mean([load(values, base, folder / str(seed)) for seed in spec["seeds"]], axis=0)
    return ensemble.calibrated(raw, spec["calibration"])
