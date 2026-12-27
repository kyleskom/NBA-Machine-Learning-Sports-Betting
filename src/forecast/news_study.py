"""Select late-report challengers on earlier seasons and audit their stability."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import (ROOT, closing_study, late_lineups, late_neural, late_trees, lineup_study,
               margins, research, study, tuning)
from .lineup_study import DEV, TEST
from .train import FIRST_TEST, KEY

MODELS = {"xgb": late_trees, "neural": late_neural}
OUT = ROOT / "Data/Backtests/news-study"
COLD = min(DEV) - 1


def fit(rows, frames, family, folds):
    """Reuse unchanged fits within one development or evaluation pass."""
    module = MODELS[family]
    cache = {}

    def members(key, group):
        if (key, group) not in cache:
            kwargs = {"early": members(key, "early")} if group == "gated" else {}
            cache[key, group] = module.fit_members(rows, frames, key, group, folds, **kwargs)
        return cache[key, group]

    return members


def score(rows, p, draws=0):
    stats = lineup_study.score(rows, p, draws)
    capped = tuning.tickets(rows.loc[p.index], p, "moneyline").stressed
    return dict(**stats, capped_floor=capped.sum() - max(0., capped.max()))


def develop(rows, frames, family):
    years = study.years_for(rows)
    earlier = rows[years < FIRST_TEST]
    members = fit(earlier, {k: v.loc[earlier.index] for k, v in frames.items()}, family, DEV)
    records = []
    module = MODELS[family]
    for key in module.CONFIGS:
        print("Development", family, key, flush=True)
        for group in ("early", "zeros", *module.GROUPS):
            for damped in (False, True):
                p = lineup_study.calibrated(earlier, members(key, group), DEV, damped)
                name = "/".join([family, key, group, "damped" if damped else "plain"])
                for year in DEV:
                    sample = p[years.loc[p.index].eq(year)]
                    records.append(dict(name=name, family=family, key=key, group=group,
                                        damped=damped, period=year, **score(earlier, sample)))
    return pd.DataFrame(records)


def select(data):
    """Use the prior ranking and a second one penalizing dependence on longshots."""
    pool = data[data.period.isin(DEV) & ~data.group.isin(["early", "zeros"])].copy()
    standard = lineup_study.select(pool)
    # Always display the strongest challenger for diagnosis, even if none
    # have a positive worst season. Never count an abstention as a win.
    pool["floor"] = pool[["floor", "capped_floor"]].min(axis=1)
    pool = pool[pool.capped_bets >= 10]
    robust = lineup_study.select(pool)
    return dict(standard=standard, robust=robust)


def years(rows, p):
    season = study.years_for(rows.loc[p.index])
    for year in (COLD, *DEV, *TEST):
        yield year, p[season.eq(year)]
    yield "later", p[season.isin(TEST)]


def estimate(rows, members, damped):
    """Use no Platt adjustment in the first validation year without earlier forecasts."""
    season = study.years_for(rows.loc[members.index])
    first = lineup_study.uncalibrated(rows, members[season == COLD], damped)
    parts = [first]
    for folds in (DEV, TEST):
        valid = members[season.between(min(folds) - 1, max(folds))]
        parts.append(lineup_study.calibrated(rows, valid, folds, damped))
    return pd.concat(parts)


def protect(early, late, changed):
    """Apply the late forecast only to games with an actual revision, after calibration."""
    if not early.index.equals(late.index) or not changed.index.equals(early.index) or changed.isna().any():
        raise ValueError("Unpaired forecasts")
    return late.where(changed, early)


def evaluate(rows, frame_sets, choices):
    all_predictions, stability = {}, []
    for family, frames in frame_sets.items():
        print("Evaluation", family, flush=True)
        members = fit(rows, frames, family, DEV + TEST)
        key = margins.ENGINES[family][1]
        for group in ("early", "changes"):
            all_predictions[family + "/" + group] = estimate(rows, members(key, group), False)
        for method, name in choices[family].items():
            _, key, group, calibration = name.split("/")
            damped = calibration == "damped"
            label = family + "/" + method
            fitted = members(key, group)
            p = estimate(rows, fitted, damped)
            control = MODELS[family].CONTROLS[group]
            all_predictions[label] = p
            all_predictions[label + "-control"] = estimate(rows, members(key, control), damped)
            changed = frames["changes"].loc[p.index, late_lineups.COLUMNS].ne(0).any(axis=1)
            early = estimate(rows, members(key, "early"), damped)
            all_predictions[label + "-protected"] = protect(early, p, changed)
            for seed in fitted:
                omitted = estimate(rows, fitted.drop(columns=seed), damped)
                later = omitted[study.years_for(rows.loc[omitted.index]).isin(TEST)]
                stability.append(dict(label=label, omitted=seed, **score(rows, later)))
    for method in ("standard", "robust"):
        a, b = (all_predictions[f"{family}/{method}"] for family in MODELS)
        all_predictions["blend/" + method] = (a + b) / 2
    return all_predictions, pd.DataFrame(stability)


def summarize(rows, predictions):
    scores, ledgers = [], []
    for label, p in predictions.items():
        sample = rows.loc[p.index]
        tickets = tuning.tickets(sample, p, "moneyline", cap=np.inf)
        ledger = sample[KEY + ["fair", "ML_Home", "ML_Away", "Home-Team-Win"]].join(tickets)
        ledgers.append(ledger.assign(label=label, capped=tuning.tickets(sample, p, "moneyline").stressed))
        for period, estimates in years(rows, p):
            scores.append(dict(label=label, period=period, **score(rows, estimates, 5000 if period == "later" else 0)))
    return pd.DataFrame(scores), pd.concat(ledgers, ignore_index=True)


def paired_inputs():
    rows, x = research.frozen()
    changes = late_lineups.load(rows)
    base = closing_study.adjusted(x)
    frame_sets = {name: module.designs(base, changes) for name, module in MODELS.items()}
    return rows.loc[changes.late_covered.eq(1)], frame_sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    paired, frame_sets = paired_inputs()
    tables, choices = [], {}
    for family, frames in frame_sets.items():
        data = develop(paired, frames, family)
        tables.append(data)
        choices[family] = select(data)
    pd.concat(tables).to_csv(out / "development.csv", index=False)
    settings = {f: module.CONFIGS for f, module in MODELS.items()}
    (out / "selection.json").write_text(json.dumps(dict(choices=choices, settings=settings), indent=2) + "\n")
    print("Locked development selections", choices, flush=True)
    predictions, stability = evaluate(paired, frame_sets, choices)
    summary, decisions = summarize(paired, predictions)
    summary.to_csv(out / "evaluation.csv", index=False)
    decisions.to_csv(out / "decisions.csv", index=False)
    stability.to_csv(out / "stability.csv", index=False)
    print(summary.pivot(index="label", columns="period", values="units").round(2).to_string())
    print(summary[summary.period.eq("later")][["label", "bets", "wins", "units", "without_best",
                                              "capped_units", "capped_floor", "gain"]].to_string(index=False))


if __name__ == "__main__":
    main()
