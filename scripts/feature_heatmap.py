"""Recompute the research plan's rolling feature comparisons from local data."""
import argparse
from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.Utils.Expected_Value import edge
from src.forecast import ROOT
from src.forecast.candidates import GROUPS, extend
from src.forecast.features import SCHEMAS, build
from src.forecast.model import fit, predict, refit_variant
from src.forecast.train import historical, simulate, split

PENALTIES = {"moneyline": 5000, "total": 500}
LABELS = {
    "market": "Market slope", "market_tail": "Market tails", "net": "Net rating",
    "win": "Win rate", "efg": "Effective FG%", "turnovers": "Turnover rate",
    "free_throws": "Free throw rate", "boards": "Offensive rebounds", "rest": "Rest days",
    "b2b": "Back-to-back", "line": "Posted total", "scoring_gap": "Scoring vs line",
    "pace": "Combined pace", "shot_mix": "Three-point share", "fatigue": "Fatigue",
    "imbalance": "Favorite strength",
}


def loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def compare(rows, years):
    x = extend(rows, build(rows))
    records, sensitivity = [], []
    for task, penalty in PENALTIES.items():
        money = task == "moneyline"
        y = rows["Home-Team-Win"] if money else (rows.Score > rows.OU).astype(int)
        eligible = rows.fair.notna() if money else rows.Score != rows.OU
        base = SCHEMAS[task]
        variants = [("remove", col, [c for c in base if c != col]) for col in base]
        variants.extend(("add", label, base + cols) for label, cols in GROUPS[task].items())
        for year in years:
            past, test = split(rows, year)
            past &= eligible
            test &= eligible
            if not test.any():
                raise ValueError(f"No eligible {task} games for season {year}")
            train, labels, held = x[past], y[past], x[test]
            fold, actual = rows[test], y[test].to_numpy()
            full = predict(held, fit(train, labels, task, penalty))
            if money:
                _, original, _ = simulate(fold, full)
            for kind, label, cols in variants:
                other = refit_variant(train, labels, held, task, penalty, cols)
                delta = loss(actual, other) - loss(actual, full)
                record = pd.DataFrame(dict(
                    task=task, year=year, experiment=kind, feature=label, date=fold.Date,
                    benefit=delta * (10000 if kind == "remove" else -10000),
                    move=100 * abs(full - other),
                ))
                if money:
                    _, sides, units = simulate(fold, other)
                    record["bets"] = np.array(sides) != "pass"
                    record["wins"] = np.array(units) > 0
                    record["units"] = units
                    # Report each original paper signal once per ablation, at its original price.
                    if kind == "remove":
                        for i, side in enumerate(original):
                            if side == "pass":
                                continue
                            game = fold.iloc[i]
                            price = game.ML_Home if side == "home" else game.ML_Away
                            before, after = (full[i], other[i]) if side == "home" else (1 - full[i], 1 - other[i])
                            sensitivity.append(dict(date=game.Date, home=game.Home, away=game.Away,
                                                    side=side, price=price, removed=label,
                                                    full_ev=edge(before, price), without_ev=edge(after, price)))
                records.append(record)
    fields = ["date", "home", "away", "side", "price", "removed", "full_ev", "without_ev"]
    return pd.concat(records, ignore_index=True), pd.DataFrame(sensitivity, columns=fields)


def summarize(records, draws):
    keys = ["task", "experiment", "feature"]
    annual = records.groupby(keys + ["year"]).agg(
        games=("date", "size"), benefit=("benefit", "mean"), move=("move", "mean"),
        bets=("bets", "sum"), wins=("wins", "sum"), units=("units", "sum")).reset_index()
    annual.loc[annual.task == "total", ["bets", "wins", "units"]] = np.nan
    pooled = []
    for key, group in records.groupby(keys):
        daily = group.groupby("date").benefit.agg(["sum", "count"]).to_numpy()
        rng = np.random.default_rng(42)
        indices = rng.integers(len(daily), size=(draws, len(daily)))
        effects = daily[:, 0][indices].sum(axis=1) / daily[:, 1][indices].sum(axis=1)
        lo, hi = np.percentile(effects, [2.5, 97.5])
        pooled.append(dict(zip(keys, key), games=len(group), benefit=group.benefit.mean(),
                           move=group.move.mean(), lo=lo, hi=hi))
    return annual, pd.DataFrame(pooled)


def heat_table(annual, pooled, metric):
    seasons = annual.pivot(index="feature", columns="year", values=metric)
    peak = max(seasons.abs().max().max(), 1e-12)
    movement = metric == "move"

    def cell(value):
        color = "43,122,207" if movement else ("0,151,109" if value > 0 else "215,69,41")
        alpha = .48 * (abs(value) / peak) ** .6
        text = f"{value:.3f}" if movement else f"{value:+.3f}"
        return f'<td style="background:rgba({color},{alpha:.3f})">{text}</td>'

    cells = ['<div class="scroll"><table><thead><tr><th scope="col">Feature</th>']
    cells += [f"<th>{year}–{str(year+1)[-2:]}<small>{int(annual[annual.year==year].games.iloc[0]):,} games</small></th>"
              for year in seasons.columns]
    cells.append("<th>Pooled</th>" + ("" if movement else "<th>95% interval</th>") + "</tr></thead><tbody>")
    for row in pooled.sort_values(metric, ascending=False).itertuples():
        cells.append(f'<tr><th scope="row">{escape(LABELS.get(row.feature, row.feature))}</th>')
        cells.extend(cell(v) for v in seasons.loc[row.feature])
        cells.append(cell(getattr(row, metric)))
        if not movement:
            cells.append(f"<td>{row.lo:+.3f} to {row.hi:+.3f}</td>")
        cells.append("</tr>")
    return "".join(cells) + "</tbody></table></div>"


def report(annual, pooled, draws):
    pages = []
    for task, penalty in PENALTIES.items():
        name = "Moneyline" if task == "moneyline" else "Game totals"
        count = pooled[pooled.task == task].games.iloc[0]
        pages.append(f'<section id="{task}"><h2>{name} · {count:,} games</h2><p>Penalty {penalty:,}</p>')
        for kind, metric, title in [("remove", "benefit", "Value of each current input"),
                                     ("remove", "move", "Probability movement after removal"),
                                     ("add", "benefit", "Value of adding each candidate group")]:
            def select(frame):
                return frame[(frame.task == task) & (frame.experiment == kind)]
            legend = ("Mean absolute change in percentage points" if metric == "move" else
                      "Log loss improvement × 10,000 · green (+) helped · red (−) hurt")
            pages.append(f"<h3>{title}</h3><p>{legend}</p>" + heat_table(select(annual), select(pooled), metric))
        pages.append("</section>")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("{{draws}}", f"{draws:,}").replace("{{tables}}", "".join(pages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/feature-importance")
    parser.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024, 2025])
    parser.add_argument("--draws", type=int, default=3000)
    args = parser.parse_args()
    if args.draws < 1 or len(set(args.years)) != len(args.years):
        parser.error("Use positive bootstrap draws and distinct season start years")
    rows, _ = historical()
    records, signals = compare(rows, sorted(args.years))
    annual, pooled = summarize(records, args.draws)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    annual.to_csv(out / "by-season.csv", index=False)
    pooled.to_csv(out / "pooled.csv", index=False)
    signals.to_csv(out / "signal-sensitivity.csv", index=False)
    (out / "heatmap.html").write_text(report(annual, pooled, args.draws), encoding="utf-8")
    print(out / "heatmap.html")


if __name__ == "__main__":
    main()
