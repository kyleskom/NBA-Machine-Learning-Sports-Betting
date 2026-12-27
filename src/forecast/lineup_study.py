"""Offline lineup ablations. Select on 2023 and 2024, then replay later seasons."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from . import (ROOT, active_units, ensemble, lineup_quality, lineups, margins,
               neural, player_models, research, study, trees, tuning)
from .train import FIRST_TEST, KEY, metrics

DEV = (FIRST_TEST - 2, FIRST_TEST - 1)
TEST = study.TEST
CONFIGS = {
    "xgb": {**{k: trees.CONFIGS[k] for k in ("xgb-3", "xgb-1", "xgb-5")},
            "all-columns": dict(trees.CONFIGS["xgb-3"], colsample_bytree=1.)},
    "neural": {**{k: neural.CONFIGS[k] for k in ("n24x8", "n8s", "n16")},
               "short": dict(neural.CONFIGS["n24x8"], l2=.03, rate=.0015, epochs=6)},
}


def baseline(x):
    blocks = research.groups("moneyline")
    return x[player_models.columns("moneyline")["impact"] + blocks["Availability"] + blocks["Simulation"]]


def designs(x, units):
    """Keep the original 41 supported moneyline inputs, varying just the lineup block."""
    base = baseline(x)
    raw = x[lineups.LINEUP_DIFF]
    quality = lineup_quality.build(x)
    if not units.index.equals(base.index) or not x.lineup_covered.eq(1).all():
        raise ValueError("Expected paired, covered lineup snapshots")
    full = base.join(raw)
    return {"none": base, "zeros": base.join(raw * 0), "zeros2": base.join(units * 0), "raw": full,
            "two-way": base.join(raw[["lineup_offense", "lineup_defense"]]),
            "adjustment": base.join(quality[["lineup_adjustment"]]),
            "adjusted": base.join(quality), "active": base.join(units),
            "residual": full}


def signals(rows, frames):
    """Descriptive correlations on earlier dates only. Never used to transform a fold."""
    years = study.years_for(rows)
    base = frames["none"]
    cols = [frames[k].drop(columns=base.columns) for k in ("raw", "adjusted", "active")]
    inputs = pd.concat(cols, axis=1)
    error = rows["Home-Team-Win"] - rows.fair
    early = years.lt(FIRST_TEST)
    scores = {}
    for year in sorted(years[early].unique()):
        use = years.eq(year)
        scores[str(year)] = inputs[use].corrwith(error[use])
    scores["pooled"] = inputs[early].corrwith(error[early])
    # Report the closest existing predictor by absolute correlation.
    overlap = inputs[early].join(base[early]).corr().loc[inputs.columns, base.columns]
    return pd.DataFrame(scores).assign(nearest=overlap.abs().idxmax(axis=1),
                                       absolute_correlation=overlap.abs().max(axis=1))


def residualize(train, test):
    """Subtract the part of each lineup input predictable from existing columns."""
    k = len(lineups.LINEUP_DIFF)
    base = train[:, :-k]
    mean, scale = base.mean(axis=0), np.maximum(base.std(axis=0), 1e-8)
    a, b = [np.column_stack((np.ones(len(z)), (z[:, :-k] - mean) / scale)) for z in (train, test)]
    beta = np.linalg.solve(a.T @ a + .001 * len(a) * np.eye(a.shape[1]), a.T @ train[:, -k:])
    return tuple(np.column_stack((z[:, :-k], z[:, -k:] - design @ beta))
                 for z, design in ((train, a), (test, b)))


def fit_members(rows, frame, family, key, group, folds, *, count=ensemble.MEMBERS):
    engine = margins.ENGINES[family][0]
    y, _, eligible = tuning.inputs(rows, frame, "moneyline")

    def fit(a, labels, b, prior, held, settings, save=None):
        if group == "residual":
            a, b = residualize(a, b)
        p = engine.predict_variant(a, labels, b, prior, held, settings, regression=True)
        return np.clip(p, 1e-6, 1 - 1e-6)

    return ensemble.member_predictions(rows, frame, (y, rows.fair, eligible), folds,
                                       CONFIGS[family][key], fit, optional=(), validation_year=min(folds) - 1,
                                       count=count)


def uncalibrated(rows, members, damped):
    p = members.mean(axis=1)
    if damped:
        fair = rows.fair.loc[p.index]
        # Same local slope at even odds, smaller corrections in the tails.
        p = expit(logit(fair) + 4 * (p - fair))
    return p


def calibrated(rows, members, folds, damped):
    p = uncalibrated(rows, members, damped)
    y = rows["Home-Team-Win"]
    if folds == DEV:
        # Match research.earlier_seasons, with one preceding calibration year per refit.
        years = study.years_for(rows.loc[p.index])
        return pd.concat([ensemble.walk_forward(rows, y, p[years.isin([t - 1, t])], [t])[0] for t in folds])
    return ensemble.walk_forward(rows, y, p, folds)[0]


def score(rows, p, draws=0):
    sample = rows.loc[p.index]
    y = sample["Home-Team-Win"]
    ledger = tuning.tickets(sample, p, "moneyline", cap=np.inf)
    capped = tuning.tickets(sample, p, "moneyline")
    stats = study.summary(sample, ledger.assign(stressed=ledger.units), draws)
    loss = metrics(y, p)["log_loss"]
    return dict(**stats, loss=loss, gain=metrics(y, sample.fair)["log_loss"] - loss,
                floor=ledger.stressed.sum() - max(0, ledger.stressed.max()),
                capped_units=capped.stressed.sum(), capped_bets=capped.units.ne(0).sum(),
                longshot_units=ledger.units[capped.units.eq(0)].sum())


def select(annual):
    """Rank candidates using only earlier seasons. Never select a placeholder."""
    data = annual[annual.period.isin(DEV) & ~annual.group.isin(["zeros", "zeros2"])]
    if data.duplicated(["name", "period"]).any():
        raise ValueError("Duplicate development year")
    ranked = data.groupby("name").agg(years=("period", "size"), volume=("bets", "min"),
                                     worst_gain=("gain", "min"), worst_floor=("floor", "min"),
                                     mean_loss=("loss", "mean"))
    pool = ranked[(ranked.years == len(DEV)) & (ranked.volume >= 20) & (ranked.worst_gain >= -.002)]
    if pool.empty:
        raise ValueError("No candidate meets the development sample and probability checks")
    return pool.sort_values(["worst_floor", "mean_loss", "name"], ascending=[False, True, True]).index[0]


def develop(rows, designs, family):
    past = study.years_for(rows) < FIRST_TEST
    early = rows.loc[past]
    years = study.years_for(early)
    records = []
    for key in CONFIGS[family]:
        print("Development", family, key, flush=True)
        for group, frame in designs.items():
            if group.startswith("zeros") and key not in (margins.ENGINES[family][1], "all-columns"):
                continue
            members = fit_members(early, frame.loc[past], family, key, group, DEV)
            for damped in (False, True):
                p = calibrated(early, members, DEV, damped)
                name = f"{family}/{key}/{group}/" + ("damped" if damped else "plain")
                for t in DEV:
                    sample = p[years.loc[p.index] == t]
                    records.append(dict(family=family, name=name, key=key, group=group, damped=damped,
                                        period=t, **score(early, sample)))
    return pd.DataFrame(records)


def finalists(data, family, winner):
    """Only the selected challenger and fixed diagnostic comparisons see later outcomes."""
    key = margins.ENGINES[family][1]
    standard = data.key.eq(key)
    control = ~data.damped & data.group.isin(["none", "zeros", "zeros2", "raw", "adjusted", "active"])
    keep = standard & (control | data.group.eq("raw"))
    if family == "xgb":
        keep |= data.key.eq("all-columns") & ~data.damped & data.group.isin(["none", "zeros", "raw"])
    return data[keep | data.name.eq(winner)].drop_duplicates("name")


def evaluate(rows, frames, candidates, winners, out):
    years = study.years_for(rows)
    summary, decisions, stability = [], [], []
    cache = {}
    for spec in candidates.itertuples():
        identity = spec.family, spec.key, spec.group
        if identity not in cache:
            cache[identity] = fit_members(rows, frames[spec.group], *identity, TEST)
        members = cache[identity]
        p = calibrated(rows, members, TEST, spec.damped)
        sample = rows.loc[p.index]
        ledger = tuning.tickets(sample, p, "moneyline", cap=np.inf)
        decisions.append(sample[KEY + ["ML_Home", "ML_Away", "Home-Team-Win", "fair"]].join(ledger)
                         .assign(name=spec.name))
        selected = winners[spec.family] == spec.name
        for t in (*TEST, "pooled"):
            pooled = t == "pooled"
            estimates = p if pooled else p[years.loc[p.index] == t]
            summary.append(dict(name=spec.name, selected=selected, period=t,
                                **score(rows, estimates, 5000 if pooled else 0)))
        if selected:
            for seed in members:
                omitted = calibrated(rows, members.drop(columns=seed), TEST, spec.damped)
                stability.append(dict(name=spec.name, omitted=seed, **score(rows, omitted)))
    report = pd.DataFrame(summary)
    report.to_csv(out / "evaluation.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "stability.csv", index=False)
    pd.concat(decisions).to_csv(out / "decisions.csv", index=False)
    print(report[report.period.eq("pooled")][["name", "selected", "bets", "wins", "units", "roi",
                                               "without_best", "capped_units", "gain"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/lineup-study")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows, x = research.frozen()
    frames = designs(x, active_units.load(rows))
    signals(rows, frames).to_csv(out / "signals.csv", index_label="feature")
    tables, candidates, winners = [], [], {}
    for family in CONFIGS:
        annual = develop(rows, frames, family)
        winner = winners[family] = select(annual)
        print("Selected", winner, flush=True)
        tables.append(annual)
        candidates.append(finalists(annual, family, winner))
    pd.concat(tables).to_csv(out / "development.csv", index=False)
    (out / "selection.json").write_text(json.dumps(dict(winners=winners, settings=CONFIGS), indent=2) + "\n")
    evaluate(rows, frames, pd.concat(candidates), winners, out)


if __name__ == "__main__":
    main()
