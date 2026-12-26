"""Render paired model comparisons from the three offline accuracy experiments."""
import argparse
from html import escape
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.feature_heatmap import heat_table
from src.forecast import ROOT, study


def grid(rows, metric, scale):
    view = rows[rows.model != rows.reference].copy()
    view["feature"] = view.model + " vs " + view.reference
    view["benefit"] = scale * view[metric]
    view["lo"] = scale * view[metric + "_low"]
    view["hi"] = scale * view[metric + "_high"]
    annual = view[view.period.astype(str).isin(map(str, study.TEST))].copy()
    annual["year"] = annual.period.astype(int)
    pooled = view[view.period == "later"]
    if pooled.empty or annual.empty or pooled[["lo", "hi"]].isna().any().any():
        raise ValueError("Incomplete paired results")
    return heat_table(annual, pooled, "benefit")


def render(out):
    template = Path(__file__).with_name("feature_heatmap.html").read_text()
    pages = [template.split("<body>")[0].replace("NBA forecast feature study", "NBA player forecast accuracy"),
             """<body><h1>Do player features improve forecasts?</h1>
             <p>Green means improvement over the named baseline. Red means deterioration.
             Each table uses its own scale. The last season is partial. Earlier seasons train the models.
             The pooled 95% intervals resample dates 3,000 times with forecasts fixed.</p>
             <p>These are historical predictions. Injury reports were retrieved after the games.
             Lines lack verified pregame timestamps. The controls and expanded models share the same dates in each comparison.</p>"""]
    errors = pd.read_csv(out / "minute-errors.csv")
    held = errors[study.years_for(errors).isin(study.TEST)]
    totals = held[["baseline_error", "adjusted_error", "learned_error"]].sum() / held.players.sum()
    pages.append(f"""<h2>Minutes per player</h2><p>Across {int(held.players.sum()):,} player-games,
        mean absolute error was <b>{totals.baseline_error:.2f}</b> minutes for recent rotations,
        <b>{totals.adjusted_error:.2f}</b> after the report adjustment and
        <b>{totals.learned_error:.2f}</b> with XGBoost. Actual minutes are scaled to regulation length.
        Players missing from the projection count toward the error.</p>""")
    for filename, heading in [("accuracy", "Player and team history"), ("report-accuracy", "Afternoon reports"),
                              ("minutes-accuracy", "Learned minute projections")]:
        table = pd.read_csv(out / (filename + ".csv"))
        for task, rows in table.groupby("task"):
            pages.append(f"<h2>{heading} · {escape(task.title())}</h2>")
            pages.append("<h3>Log loss improvement × 10,000</h3>" + grid(rows, "gain", 10000))
            pages.append("<h3>Accuracy change in percentage points</h3>" + grid(rows, "accuracy_gain", 100))
    pages.append("</body></html>")
    return "".join(pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/deep-dive")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    path = args.out / "accuracy.html"
    path.write_text(render(args.out))
    print(path)
    if args.show:
        import webbrowser
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
