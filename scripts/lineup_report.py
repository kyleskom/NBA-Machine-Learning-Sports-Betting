"""Pair lineup-study decisions, decompose changed picks and chart simulated returns."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.feature_heatmap import heat_table
from src.forecast import ROOT, margins, study
from src.forecast.train import KEY


def compare(before, after):
    """Compare the same offers. A side reversal counts as both removed and added."""
    cols = KEY + ["Home-Team-Win", "ML_Home", "ML_Away", "fair"]
    if before.duplicated(KEY).any() or not before[cols].equals(after[cols]):
        raise ValueError("Expected identical, unique priced games")
    changed = before.pick.ne(after.pick)
    removed = changed & before.pick.ne("pass")
    added = changed & after.pick.ne("pass")
    effects = after.units - before.units
    return dict(probability_change_pp=100 * (before.probability - after.probability).abs().mean(),
                changed=changed.sum(), added=added.sum(), added_wins=(after.units[added] > 0).sum(),
                added_units=after.units[added].sum(), removed=removed.sum(),
                removed_wins=(before.units[removed] > 0).sum(), removed_units=before.units[removed].sum(),
                net_change=effects.sum())


def report(data):
    groups = {name: g.sort_values(KEY).reset_index(drop=True) for name, g in data.groupby("name")}
    records, changes = [], []
    for name, frame in groups.items():
        family, key, group, _ = name.split("/")
        years = study.years_for(frame)
        for year in [*sorted(years.unique()), "pooled"]:
            pooled = year == "pooled"
            sample = frame if pooled else frame[years == year]
            row = dict(feature=name, year=year, games=len(sample), units=sample.units.sum())
            if pooled:
                daily = sample.groupby("Date").units.sum().to_numpy()
                gains = np.random.default_rng(42).choice(daily, (5000, len(daily))).sum(axis=1)
                row["lo"], row["hi"] = np.quantile(gains, [.025, .975])
            records.append(row)
        mask = "zeros2" if group in ("two-way", "active", "adjusted", "zeros2") else "zeros"
        for baseline in ("none", mask):
            ref = f"{family}/{margins.ENGINES[family][1]}/{baseline}/plain"
            if key == "all-columns":
                ref = f"{family}/{key}/{baseline}/plain"
            if name != ref:
                changes.append(dict(reference=ref, name=name, **compare(groups[ref], frame)))
    return pd.DataFrame(records), pd.DataFrame(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/lineup-study")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(args.out / "decisions.csv", float_precision="round_trip")
    records, changes = report(data)
    changes.to_csv(args.out / "changes.csv", index=False)
    dev = pd.read_csv(args.out / "development.csv")
    dev = dev[dev.name.isin(records.feature)].rename(columns={"period": "year", "name": "feature"})
    records = pd.concat([dev[["feature", "year", "games", "units"]], records], ignore_index=True)
    records.units = records.units.round(8)
    records.to_csv(args.out / "seasons.csv", index=False)
    selected = json.loads((args.out / "selection.json").read_text())["winners"].values()
    records["feature"] = records.feature.map(
        lambda name: ("Selected · " if name in selected else "") + name.replace("/", " / "))
    template = Path(__file__).with_name("feature_heatmap.html").read_text().split("<body>")[0]
    pooled = records.year.eq("pooled")
    html = template + """<body><h1>Did the lineup inputs help?</h1>
    <p>Net simulated units on the same games. Green indicates a gain and red a loss.
    The first two seasons informed selection. The total and interval cover only the two later seasons.
    Intervals resample complete game dates 5,000 times with predictions fixed.
    The 2026–27 sample is partial. Zero can mean no qualifying bets.
    The test seasons have been examined repeatedly.</p>
    <p>Selected marks the two models chosen on earlier seasons. Other rows are diagnostic.
    Rows show the model, setting, feature group and probability adjustment.
    None omits the lineup block. Zeros and zeros2 add five and two empty columns respectively.
    Raw uses all five ratings. Two-way keeps offense and defense.
    Active weights historical units by availability. Adjusted discounts overlapping player estimates.
    Damped reduces corrections near extreme prices.</p>"""
    table = heat_table(records[~pooled], records[pooled], "units")
    html += table.replace("<th>Pooled</th>", "<th>Later only</th>") + "</body></html>"
    path = args.out / "heatmap.html"
    path.write_text(html, encoding="utf-8")
    print(path)
    if args.show:
        import webbrowser
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
