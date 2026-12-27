"""Paired walk-forward study of moneyline calibration and later injury updates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import (ROOT, late_lineups, lineup_quality, lineup_study, margins, research,
               study, tuning, underdogs)
from .train import KEY, metrics


def adjusted(x):
    return lineup_study.baseline(x).join(lineup_quality.build(x))


def updates(frame, changes, columns):
    """Compare interventions on exactly the same games, including during training."""
    if not frame.index.equals(changes.index):
        raise ValueError("Misaligned late reports")
    original = frame.loc[changes.late_covered.eq(1)]
    delta = changes.loc[original.index, columns]
    if not np.isfinite(delta.to_numpy()).all():
        raise ValueError("Missing changes on covered games")
    refreshed = original.copy()
    for name in columns:
        refreshed[name.replace("late_", "report_")] += delta[name]
    return {"early": original, "refresh": refreshed, "zeros": original.join(delta * 0),
            "changes": original.join(delta)}


def breakdown(sample, p):
    """Assign the underdog from the pregame market, independently of model picks."""
    home = sample.fair < .5
    data = pd.DataFrame(dict(market=sample.fair.where(home, 1 - sample.fair),
                             forecast=p.where(home, 1 - p),
                             won=sample["Home-Team-Win"].where(home, 1 - sample["Home-Team-Win"])))
    bands = pd.cut(data.market, [0, .2, .3, .4, .5], right=False)
    return data.groupby(bands, observed=True).agg(games=("won", "size"), fair=("market", "mean"),
                                                 prediction=("forecast", "mean"), actual=("won", "mean"))


def evaluate(rows, designs, cohort, records, bands, decisions):
    for family, (_, key) in margins.ENGINES.items():
        for block, frame in designs.items():
            print(cohort, family, block, len(frame), flush=True)
            data = rows.loc[frame.index]
            years = study.years_for(data)
            # One set of expanding fits. Exclude older validation blocks from
            # each calibration to preserve the original study's time windows.
            members = lineup_study.fit_members(data, frame, family, key, block,
                                                lineup_study.DEV + lineup_study.TEST)
            for folds in (lineup_study.DEV, lineup_study.TEST):
                valid = members[years.loc[members.index].between(min(folds) - 1, max(folds))]
                for name, p in [
                    ("platt", lineup_study.calibrated(data, valid, folds, False)),
                    ("anchored", underdogs.calibrate(data, valid, folds)),
                ]:
                    label = dict(cohort=cohort, family=family, inputs=block, calibration=name)
                    sample = data.loc[p.index]
                    ledger = tuning.tickets(sample, p, "moneyline", cap=np.inf)
                    decisions.append(sample[KEY + ["fair", "ML_Home", "ML_Away", "Home-Team-Win"]]
                                     .join(ledger).assign(**label))
                    periods = list(folds)
                    if folds == lineup_study.TEST:
                        periods.append("later")
                        bands.append(breakdown(sample, p).assign(**label))
                    for year in periods:
                        estimates = p if year == "later" else p[years.loc[p.index].eq(year)]
                        scores = lineup_study.score(data, estimates, 5000 if year == "later" else 0)
                        brier = metrics(data.loc[estimates.index, "Home-Team-Win"], estimates)["brier"]
                        records.append(dict(**label, period=year, brier=brier, **scores))


def attribution(decisions, rows, changes):
    """Separate the effect of refitting on games with and without a late update."""
    later = study.years_for(rows).isin(lineup_study.TEST) & changes.late_covered.eq(1)
    changed = changes[late_lineups.COLUMNS].ne(0).any(axis=1)
    flags = rows.loc[later, KEY].assign(changed=changed)
    pairs = decisions[decisions.cohort.eq("paired")].merge(flags, on=KEY, validate="many_to_one")
    groups = ["family", "calibration", "inputs", "changed"]
    return pairs.assign(bet=pairs.pick.ne("pass"), win=pairs.units.gt(0)).groupby(groups).agg(
        games=("Date", "size"), bets=("bet", "sum"), wins=("win", "sum"), units=("units", "sum"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/closing-study")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    rows, x = research.frozen()
    base = adjusted(x)
    records, bands, decisions = [], [], []
    evaluate(rows, {"early": base}, "all", records, bands, decisions)
    changes = late_lineups.load(rows)
    evaluate(rows, updates(base, changes, late_lineups.COLUMNS), "paired", records, bands, decisions)
    report = pd.DataFrame(records)
    report.to_csv(out / "evaluation.csv", index=False)
    pd.concat(bands).to_csv(out / "underdogs.csv", index_label="market_probability")
    ledger = pd.concat(decisions)
    ledger.to_csv(out / "decisions.csv", index=False)
    attribution(ledger, rows, changes).to_csv(out / "changes.csv")
    print(report[report.period.eq("later")][["cohort", "family", "inputs", "calibration", "games",
        "bets", "wins", "units", "roi", "without_best", "capped_units", "gain"]].to_string(index=False))


if __name__ == "__main__":
    main()
