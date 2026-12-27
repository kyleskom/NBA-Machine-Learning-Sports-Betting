"""Rebuild the player study, compare fixed policies and render offline feature heat maps."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.feature_heatmap import heat_table, loss
from src.Players.store import DB_PATH
from src.forecast import ROOT, study
from src.forecast.model import _fit, _predict
from src.forecast.train import KEY, metrics, split

PERIODS = {"earlier": study.EARLY, "development": study.DEV, "later": study.TEST}


def comparisons(rows, predictions):
    fields = KEY + ["ML_Home", "ML_Away", "Win_Margin"]
    rows = rows[fields + ["Home-Team-Win"]]
    years = study.years_for(rows)
    summaries, tickets, grid = [], [], []
    adaptive, choices = study.adaptive(rows, predictions)
    candidates = predictions.loc[:, ~predictions.columns.str.startswith(("Drop ", "Without "))]
    candidates = candidates.assign(Adaptive=adaptive)
    for name, p in candidates.items():
        valid = p.notna()
        cap = np.inf if name in ("No vig", "Control") else 4
        ledger = study.policy(rows[valid], p[valid], .02, cap)
        for period, seasons in PERIODS.items():
            if not valid[years.isin(seasons)].all():
                continue
            for label in [period, *seasons]:
                sample = rows[years.isin(seasons if label == period else [label])]
                selected = ledger.loc[sample.index]
                stats = study.summary(sample, selected, 5000 if label == period else 0)
                scores = metrics(sample["Home-Team-Win"], selected.probability)
                summaries.append(dict(model=name, period=label, **(scores | stats)))
            if period == "development" and name != "Adaptive":
                dev = rows[years.isin(seasons)]
                for threshold in (.02, .05):
                    for limit in (4, np.inf):
                        result = study.policy(dev, p.loc[dev.index], threshold, limit)
                        grid.append(dict(model=name, threshold=threshold, cap=limit, **study.summary(dev, result)))
        tickets.append(ledger.assign(model=name).join(rows[fields]))
    return pd.DataFrame(summaries), pd.concat(tickets), pd.DataFrame(grid), choices


def interval(dates, values, draws):
    daily = pd.DataFrame(dict(date=np.asarray(dates), value=values)).groupby("date").value.agg(["sum", "count"])
    rng = np.random.default_rng(42)
    sampled = rng.integers(len(daily), size=(draws, len(daily)))
    mean = daily["sum"].to_numpy()[sampled].sum(1) / daily["count"].to_numpy()[sampled].sum(1)
    return np.percentile(mean, [2.5, 97.5])


def sensitivity(rows, pred, draws):
    """Compare dropping inputs on identical games, including passes as zero profit."""
    years = study.years_for(rows)
    y = rows["Home-Team-Win"].to_numpy()
    results = []
    for prefix, base in [("Without ", "Combined / 500"), ("Drop ", "Compact")]:
        full = study.policy(rows, pred[base], .02, 4)
        for key in pred:
            if not key.startswith(prefix):
                continue
            other = study.policy(rows, pred[key], .02, 4)
            diffs = {
                "loss": (loss(y, other.probability) - loss(y, full.probability)) * 10000,
                "profit": (full.stressed - other.stressed) * 100,
            }
            for metric, values in diffs.items():
                for year in [*study.DEV, *study.TEST, "pooled"]:
                    subset = values if year == "pooled" else values[years == year]
                    lo, hi = interval(rows.Date, subset, draws) if year == "pooled" else (None, None)
                    results.append(dict(model=base, feature=key[len(prefix):], metric=metric, year=year,
                                        games=len(subset), benefit=subset.mean(), lo=lo, hi=hi))
    return pd.DataFrame(results)


def render(effects, summaries, draws):
    template = Path(__file__).with_name("feature_heatmap.html").read_text()
    head = template.split("<body>")[0].replace("NBA forecast feature study", "NBA player and schedule study")
    pages = [head, """<body><h1>NBA moneyline feature study</h1>
    <p>Expanding fits using prior dates only. Development covers seasons starting in 2021–24.
    Later tests cover 2025–26 and the incomplete 2026–27 archive. Prices have unverified timing.</p>
    <nav><a href="#groups">Feature groups</a><a href="#inputs">Individual inputs</a></nav>
    <h2>Simulated returns on later dates</h2><p>One unit risked. Winning profit reduced by 1%.
    Compact was selected on the original development data. The later sample has been reviewed
    multiple times. Treat all results as exploratory, including the refits using calendar rest.</p>"""]
    later = summaries[summaries.period == "later"].set_index("model")
    detail = later.loc[["Control", "Compact", "Blend", "Adaptive", "Player / 500", "Situation / 500"],
                       ["bets", "wins", "units", "roi", "low", "high", "drawdown", "log_loss"]].copy()
    detail.rename(columns={"low": "95% low", "high": "95% high"}, inplace=True)
    pages.append('<div class="scroll">' + detail.to_html(border=0, na_rep="—", float_format=lambda x:f"{x:.4f}") + "</div>")
    pages.append("""<p>ROI and its interval are fractions of stake. Intervals resample active dates.
    Negative periods and uncertainty remain relevant even when the pooled simulation is positive.</p>""")
    effects = effects.copy()
    names = {f: f.replace("rot_", "Rotation ").replace("_", " ").capitalize()
             for f in effects.feature if "_" in f and f not in ("free_throws", "market_tail")}
    effects["feature"] = effects.feature.replace(names)
    for model, anchor in [("Combined / 500", "groups"), ("Compact", "inputs")]:
        pages.append(f'<h2 id="{anchor}">{escape(model)} · remove one at a time</h2>')
        for metric, title in [("profit", "Additional simulated units per 100 games"),
                              ("loss", "Log loss improvement × 10,000")]:
            view = effects[(effects.model == model) & (effects.metric == metric)]
            pages.append(f"<h3>{title}</h3><p>Green (+) helped · red (−) hurt · shading scales within each table</p>")
            annual = view[view.year != "pooled"].copy()
            annual["year"] = annual.year.astype(int)
            pages.append(heat_table(annual, view[view.year == "pooled"], "benefit"))
    pages.append(f"""<h3>Reading the results</h3><p>Each cell compares a fresh fit with and without that input.
    Profit counts passes as zero and can change sharply when a prediction crosses the 2% rule.
    Pooled results weight games equally. Intervals resample game dates {draws:,} times with forecasts fixed.
    They omit retraining and selection uncertainty. Inputs can be correlated. Removing the market slope retains
    the no-vig offset. The earlier stress test is recorded separately in models.csv.</p></body></html>""")
    return "".join(pages)


def save_models(rows, x, groups, predictions, out):
    sets = study.model_sets(groups)
    variants = {"Compact": study.compact_columns(groups), "Situation / 500": sets["Situation"],
                "Combined / 500": sets["Combined"]}
    for year in study.TEST:
        past, test = split(rows, year)
        train, labels, held = x[past], rows.loc[past, "Home-Team-Win"], x[test]
        models = {}
        for name, cols in variants.items():
            model = _fit(train, labels, "moneyline", 500, cols)
            np.testing.assert_allclose(_predict(held, model), predictions.loc[held.index, name], atol=1e-9)
            models[name] = model
        payload = dict(year=year, through=rows.Date[past].max(), models=models,
                       blend="equal mean of the three home probabilities", research_only=True)
        (out / f"moneyline-{year}.json").write_text(json.dumps(payload, indent=2, allow_nan=False))


def export(rows, x, groups, audit, predictions, out, draws):
    out.mkdir(parents=True, exist_ok=True)
    dev_test = rows[study.years_for(rows).isin(study.DEV + study.TEST)]
    summaries, tickets, grid, choices = comparisons(rows.loc[predictions.index], predictions)
    study.stress_test(tickets[tickets.model == "Blend"]).to_csv(out / "blend-stress.csv", index=False)
    effects = sensitivity(dev_test, predictions.loc[dev_test.index], draws)
    save_models(rows, x, groups, predictions, out)
    for filename, contents in [("models", summaries), ("decisions", tickets), ("development-grid", grid),
                              ("feature-effects", effects), ("score-audit", audit), ("adaptive", choices)]:
        contents.to_csv(out / f"{filename}.csv", index=False)
    source = pd.concat([rows[KEY + ["SnapshotDate", "ML_Home", "ML_Away", "Win_Margin", "Score"]], x], axis=1)
    fingerprint = sha256(source.to_csv(index=False, float_format="%.10g").encode()).hexdigest()
    meta = dict(games=len(rows), through=rows.Date.max(), paired_rotations=int(x.rot_covered.sum()),
                data_sha256=fingerprint, groups=groups, thresholds=[.02, .05], stress=study.COST)
    (out / "inputs.json").write_text(json.dumps(meta, indent=2))
    (out / "heatmap.html").write_text(render(effects, summaries, draws))
    print(out / "heatmap.html")
    print(summaries[(summaries.period == "later") & summaries.model.isin(["Compact", "Blend", "Adaptive"])]
          .round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/player-study")
    parser.add_argument("--draws", type=int, default=3000)
    parser.add_argument("--legacy-rest", action="store_true", help="Reproduce the original archive experiment")
    args = parser.parse_args()
    if args.legacy_rest and args.out == parser.get_default("out"):
        args.out = args.out.with_name("legacy-study")
    if args.draws <= 0:
        parser.error("Require positive draws")
    rows, x, groups, audit = study.data(args.players, study.END, repair_rest=not args.legacy_rest)
    directory = args.out / "folds"
    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for year in study.EARLY + study.DEV + study.TEST:
        print(year, flush=True)
        part = study.folds(rows, x, groups, [year], ablations=True)
        part.to_csv(directory / f"{year}.csv")
        parts.append(part)
    pred = pd.concat(parts)
    export(rows, x, groups, audit, pred, args.out, args.draws)


if __name__ == "__main__":
    main()
