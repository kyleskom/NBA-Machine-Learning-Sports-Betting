"""Re-fit the selected neural and boosted models and the three-way moneyline blend."""
import argparse
from html import escape
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.player_study import heat_table, interval, loss
from src.Players.store import DB_PATH
from src.forecast import ROOT, study, tuning
from src.forecast.total_features import build_totals
from src.forecast.train import KEY


def diagnostics(rows, labels, full, reduced, task, name, group, draws):
    years = study.years_for(rows)
    delta = {"loss": 10000 * (loss(labels, reduced) - loss(labels, full))}
    if task == "moneyline":
        delta["profit"] = 100 * (tuning.tickets(rows, full, task).stressed -
                                 tuning.tickets(rows, reduced, task).stressed)
    for metric, values in delta.items():
        for year in (*study.TEST, "pooled"):
            subset = values if year == "pooled" else values[years == year]
            lo, hi = interval(rows.Date, subset, draws) if year == "pooled" else (None, None)
            yield dict(task=task, model=name, feature=group, metric=metric, year=year,
                       games=len(subset), benefit=subset.mean(), lo=lo, hi=hi)


def ablate(rows, x, features, groups, task, out, draws):
    directory = out / task
    selected = json.loads((directory / "selection.json").read_text())
    recorded = pd.read_csv(directory / "probabilities.csv")
    labels, offsets, eligible = tuning.inputs(rows, x, task)
    test = rows[eligible & study.years_for(rows).isin(study.TEST)]
    pd.testing.assert_frame_equal(test[KEY].reset_index(drop=True), recorded[KEY], check_dtype=False)
    np.testing.assert_array_equal(labels.loc[test.index], recorded.actual)
    methods = {}
    for family, key, params, estimator in tuning.variants():
        if family in ("neural", "xgb") and key == selected[family]:
            methods[family] = [(list(features.columns), params, estimator)]
    if task == "moneyline":
        sets = study.model_sets(groups)
        methods["Blend"] = [(cols, {"penalty": 500}, tuning.ridge) for cols in
                            (sets["Situation"], sets["Combined"], study.compact_columns(groups))]
        recorded["Blend"] = pd.concat([pd.read_csv(out / "folds" / f"{year}.csv")
                                       for year in study.TEST], ignore_index=True).Blend
    for family, components in methods.items():
        print(task, family, flush=True)
        def forecast(exclude):
            # Keep dimensionality, seed and initial neural weights fixed across refits.
            masked = features.copy()
            masked[exclude] = 0.
            estimates = []
            for columns, params, estimator in components:
                runs = [tuning.predict_fold(rows, masked[columns], labels, offsets, eligible,
                                            year, params, estimator) for year in study.TEST]
                estimates.append(pd.concat(runs))
            return pd.concat(estimates, axis=1).mean(axis=1)
        full = forecast([])
        np.testing.assert_allclose(full, recorded[family], atol=1e-6, rtol=1e-6)
        for group, columns in groups.items():
            yield from diagnostics(test, labels.loc[test.index], full, forecast(columns),
                                   task, selected.get(family, family), group, draws)


def render(effects, draws):
    template = Path(__file__).with_name("feature_heatmap.html").read_text()
    pages = [template.split("<body>")[0], """<body><h1>Which inputs helped each model?</h1>
    <p>Each row compares the full model with a refit that masks one feature group.
    Green means the group helped, red means it hurt. Each table scales separately.
    The 2026–27 sample is incomplete. The 95% intervals resample game dates with forecasts fixed.
    Selection uncertainty and training variation are excluded. Related features can substitute for each other.</p>
    <p>Profit uses a one-unit stake, 2% estimated return threshold, +400 cap and a 1% haircut on wins.
    Archived prices have unverified timing. Too few totals have payout prices to chart profit.
    Moneyline refits retain the market probability offset even when masking market calibration.</p>
    <p><a href="heatmap.html">Moneyline study and individual inputs</a></p>"""]
    for (task, model, metric), view in effects.groupby(["task", "model", "metric"]):
        title = "Log loss improvement × 10,000" if metric == "loss" else "Simulated units gained per 100 games"
        pages.append(f"<h2>{escape(task.title())} · {escape(model)}</h2><p>{title}</p>")
        annual = view[view.year != "pooled"].copy()
        annual["year"] = annual.year.astype(int)
        pages.append(heat_table(annual, view[view.year == "pooled"], "benefit"))
    pages.append(f"<p>{draws:,} paired bootstrap draws per pooled row. Research only.</p></body></html>")
    return "".join(pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/player-study")
    parser.add_argument("--draws", type=int, default=3000)
    parser.add_argument("--show", action="store_true", help="Open the local HTML report after building")
    args = parser.parse_args()
    if args.draws <= 0:
        parser.error("Require positive draws")
    rows, x, groups, _ = study.data(args.players, study.END)
    rest = rows[KEY + ["archived_Home", "archived_Away", "Days-Rest-Home", "Days-Rest-Away"]]
    rest.to_csv(args.out / "rest-audit.csv", index=False)
    money = x[study.model_sets(groups)["Combined"]]
    effects = list(ablate(rows, x, money, groups, "moneyline", args.out, args.draws))
    totals, groups = build_totals(rows, x, args.players)
    effects.extend(ablate(rows, x, totals, groups, "total", args.out, args.draws))
    frame = pd.DataFrame(effects)
    frame.to_csv(args.out / "model-effects.csv", index=False)
    (args.out / "model-heatmap.html").write_text(render(frame, args.draws))
    print(args.out / "model-heatmap.html")
    if args.show:
        import webbrowser
        webbrowser.open((args.out / "model-heatmap.html").resolve().as_uri())


if __name__ == "__main__":
    main()
