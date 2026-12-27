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


def compare_tasks(out, name, rows, x, signals, groups=None):
    """Use team differences for winners and team sums for totals in both studies."""
    results = []
    for task, columns in [("moneyline", MONEY), ("total", TOTAL)]:
        suffix = "_sum" if task == "total" else ""
        mapping = {k: [c + suffix for c in cols] for k, cols in (groups or {}).items()}
        selected = ([c for cols in mapping.values() for c in cols] if mapping else
                    [c for c in signals if c.endswith("_sum") == (task == "total")])
        table, pred = accuracy.compare(rows, x, task, x[columns], signals[selected], mapping, reports=True)
        pred.to_csv(out / f"{task}-{name}-predictions.csv", index=False)
        results.append(table)
    summary = pd.concat(results, ignore_index=True)
    summary.to_csv(out / f"{name}-accuracy.csv", index=False)
    return summary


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
    seasons = study.years_for(eligible)
    print(eligible.groupby(seasons).size())
    if (seasons < study.TEST[0]).sum() < 100:
        raise ValueError("Require at least 100 prior games with report coverage")
    summary = compare_tasks(args.out, "report", eligible, x, extra, availability.GROUPS)
    print(summary[summary.period == "later"][["task", "model", "games", "accuracy", "log_loss", "gain"]]
          .round(6).to_string(index=False))
    from src.forecast.minute_model import fit_minutes, role_changes
    # Fit 2024–25 projections from the 2023–24 archive, then roll forward.
    # This makes the game model's training inputs out-of-fold too.
    prior_year = study.TEST[0] - 1
    if (study.years_for(players) < prior_year).any():
        learned = fit_minutes(players, (prior_year, *study.TEST))
        sample = eligible[seasons >= prior_year]
        signals = role_changes(sample, players, learned)
        compare_tasks(args.out, "minutes", sample, x.loc[sample.index], signals)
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
