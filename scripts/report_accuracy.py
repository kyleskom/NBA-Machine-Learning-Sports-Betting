"""Compare forecasts at matched afternoon report cutoffs using archived NBA PDFs."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.backfill_injury_reports import ARCHIVE, schedule
from src.forecast import accuracy, availability, study
from src.forecast.features import build, MONEY, TOTAL
from src.forecast.train import historical
from src.Players.store import DB_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=Path, default=DB_PATH)
    parser.add_argument("--reports", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=ARCHIVE.parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, _ = historical()
    rows = rows[(rows.Date >= "2023-10-01") & (rows.Date < study.END)]
    rows, _, finals = study.reconcile(rows, args.players)
    rows = study.rebuild_rest(rows, rows, finals)
    if not (rows.SnapshotDate < rows.Date).all():
        raise ValueError("Invalid snapshot dates")
    extra, audit, errors, players = availability.build_reports(rows, schedule(), args.players, args.reports)
    audit.to_csv(args.out / "report-coverage.csv", index=False)
    print(audit.status.value_counts().to_string())
    if extra.empty or errors.empty:
        raise ValueError("No matched afternoon reports and player histories")
    eligible = rows.loc[extra.index]
    x = build(eligible)
    print(eligible.groupby(study.years_for(eligible)).size())
    if sum(study.years_for(eligible) < study.TEST[0]) < 100:
        raise ValueError("Require at least 100 prior games with report coverage")
    results = []
    for task, cols in [("moneyline", MONEY), ("total", TOTAL)]:
        suffix = "_sum" if task == "total" else ""
        mapping = {name: [c + suffix for c in values] for name, values in availability.GROUPS.items()}
        features = extra[[col for group in mapping.values() for col in group]]
        table, pred = accuracy.compare(eligible, x, task, x[cols], features, mapping, reports=True)
        pred.to_csv(args.out / f"{task}-report-predictions.csv", index=False)
        results.append(table)
    summary = pd.concat(results, ignore_index=True)
    summary.to_csv(args.out / "report-accuracy.csv", index=False)
    print(summary[summary.period == "later"][["task", "model", "games", "accuracy", "log_loss", "gain"]]
          .round(6).to_string(index=False))
    from src.forecast.minute_model import fit_minutes, role_changes
    # Fit 2024–25 projections from the 2023–24 archive, then roll forward.
    # This makes the game model's training inputs out-of-fold too.
    prior_year = study.TEST[0] - 1
    if (study.years_for(players) < prior_year).any():
        learned = fit_minutes(players, (prior_year, *study.TEST))
        sample = eligible[study.years_for(eligible) >= prior_year]
        signals = role_changes(sample, players, learned)
        experiments = []
        for task, cols in [("moneyline", MONEY), ("total", TOTAL)]:
            new = signals[[c for c in signals if c.endswith("_sum") == (task == "total")]]
            table, pred = accuracy.compare(sample, x.loc[sample.index], task, x.loc[sample.index, cols],
                                           new, {}, reports=True)
            experiments.append(table)
            pred.to_csv(args.out / f"{task}-minutes-predictions.csv", index=False)
        pd.concat(experiments, ignore_index=True).to_csv(args.out / "minutes-accuracy.csv", index=False)
    else:
        learned = fit_minutes(players)
    known = players.loc[learned.index]
    # Replace the known-player error only. Players completely absent from the
    # prior rotation receive zero predicted minutes under all three methods.
    difference = (learned - known.actual).abs() - (known.baseline - known.actual).abs()
    changes = difference.groupby([known.Date, known.team]).sum().rename("change")
    errors = errors.join(changes, on=["Date", "team"], validate="one_to_one")
    errors["learned_error"] = errors.baseline_error + errors.pop("change")
    errors.to_csv(args.out / "minute-errors.csv", index=False)
    later = errors[study.years_for(errors).isin(study.TEST)]
    if later.learned_error.isna().any():
        raise ValueError("Missing held-out minutes")
    print("Later player minute MAE", later[["baseline_error", "adjusted_error", "learned_error"]].sum() / later.players.sum())


if __name__ == "__main__":
    main()
