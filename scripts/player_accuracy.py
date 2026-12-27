"""Compare the new player and possession models against fixed research baselines."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.Players.store import DB_PATH
from src.forecast import ROOT, study, accuracy
from src.forecast.player_form import build_form
from src.forecast.player_impact import build_impact
from src.forecast.possessions import build_possessions
from src.forecast.total_features import build_totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/deep-dive")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, x, groups, _ = study.data(args.players, study.END)
    blocks = [builder(rows, args.players) for builder in (build_impact, build_form, build_possessions)]
    runs = []
    for task in accuracy.SETTINGS:
        base = (x[study.model_sets(groups)["Combined"]] if task == "moneyline"
                else build_totals(rows, x, args.players)[0])
        extra, mapping = accuracy.features_for(task, blocks)
        print(task, "original", base.shape, "new", extra.shape, flush=True)
        data = pd.concat([rows[["Date", "Home", "Away", "Score", "Win_Margin", "OU", "fair"]], base, extra], axis=1)
        digest = sha256(data.to_csv(index=False, float_format="%.10g").encode()).hexdigest()
        manifest = dict(groups=mapping, inputs_sha256=digest, settings=accuracy.SETTINGS[task])
        (args.out / f"{task}-features.json").write_text(json.dumps(manifest, indent=2))
        table, forecasts = accuracy.compare(rows, x, task, base, extra, mapping)
        forecasts.to_csv(args.out / f"{task}-predictions.csv", index=False)
        print(table[table.period == "later"][["model", "games", "accuracy", "log_loss", "gain"]]
              .round(6).to_string(index=False), flush=True)
        runs.append(table)
    pd.concat(runs, ignore_index=True).to_csv(args.out / "accuracy.csv", index=False)


if __name__ == "__main__":
    main()
