"""Tune each family on past seasons and save its two subsequent evaluation fits."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.Players.store import DB_PATH
from src.forecast import ROOT, study, tuning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["moneyline", "total", "both"], default="both")
    parser.add_argument("--players", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/player-study")
    parser.add_argument("--legacy-rest", action="store_true", help="Reproduce the original archive experiment")
    args = parser.parse_args()
    if args.legacy_rest and args.out == parser.get_default("out"):
        args.out = args.out.with_name("legacy-study")
    rows, x, groups, audit = study.data(args.players, study.END, repair_rest=not args.legacy_rest)
    args.out.mkdir(exist_ok=True, parents=True)
    audit.to_csv(args.out / "score-audit.csv", index=False)
    tasks = ("moneyline", "total") if args.task == "both" else [args.task]
    for task in tasks:
        if task == "moneyline":
            task_groups = groups
            features = x[study.model_sets(groups)["Combined"]]
        else:
            from src.forecast.total_features import build_totals
            features, task_groups = build_totals(rows, x, args.players)
        print(task, features.shape, flush=True)
        result = tuning.search(rows, x, features, task, args.out)
        (args.out / task / "groups.json").write_text(json.dumps(task_groups, indent=2))
        print(result[result.period == "pooled"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
