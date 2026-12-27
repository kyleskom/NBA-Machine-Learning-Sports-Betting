"""Chart walk-forward forecast gains over both the market and prior ensembles."""
import argparse
from html import escape
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.feature_heatmap import heat_table
from src.forecast import ROOT, accuracy, study
from src.forecast.train import KEY


def effects(frame, task):
    """Compare probabilities on identical game keys. Report changes in log loss × 10,000."""
    view = frame[frame.task == task].copy()
    view["label"] = view.family + " / " + view.features
    p = view.pivot(index=KEY, columns="label", values="probability")
    targets = view[KEY + ["actual"]].drop_duplicates().set_index(KEY)
    if targets.index.duplicated().any() or p.isna().any().any() or p.empty:
        raise ValueError("Expected paired probabilities and identical outcomes")
    y = targets.actual.reindex(p.index)
    dates = p.index.get_level_values("Date")
    years = study.years_for(pd.DataFrame({"Date": dates})).to_numpy()
    baseline = "control / " + ("Market" if task == "moneyline" else "Coin")
    for name in p:
        family, label = name.split(" / ")
        if name == baseline:
            continue
        refs = [baseline]
        if family != "control" and label not in ("Previous", "Independent"):
            refs.append(family + " / Previous")
        without = family + " / Market error without lineups"
        if label == "Market error" and without in p:
            refs.append(without)
        for ref in refs:
            for year in [*sorted(set(years)), "pooled"]:
                pooled = year == "pooled"
                use = years > 0 if pooled else years == year
                change = accuracy.paired(y[use], p[ref][use], p[name][use], dates[use],
                                         draws=3000 if pooled else 0)
                yield dict(task=task, feature=name, reference=ref, year=year, games=use.sum(),
                           benefit=10000 * change["gain"], lo=10000 * change.get("gain_low", float("nan")),
                           hi=10000 * change.get("gain_high", float("nan")))


def render(table):
    pages = [Path(__file__).with_name("feature_heatmap.html").read_text().split("<body>")[0],
             """<body><h1>Which additions improved the forecasts?</h1>
             <p>Log loss improvement × 10,000. Green favors the new fit. Red favors the reference.
             Each row uses the same games as its reference. Each table has its own color scale.</p>
             <p>Market uses the no-vig moneyline. Coin uses 50% on non-push totals.
             Previous is the calibrated five-member player ensemble. Single additions are separate refits.
             Combined uses all available groups. Independent has no odds inputs.
             Market error without lineups holds the probability correction method fixed
             and removes only the lineup inputs.</p>"""]
    for (task, ref), rows in table.groupby(["task", "reference"]):
        pages.append(f"<h2>{escape(task.title())} compared with {escape(ref)}</h2>")
        pages.append(heat_table(rows[rows.year != "pooled"], rows[rows.year == "pooled"], "benefit"))
    pages.append("""<p>Intervals resample whole game dates 3,000 times with predictions fixed.
        These comparisons omit model selection uncertainty. The latest season is partial.
        A better probability score alone cannot establish a profit.</p></body></html>""")
    return "".join(pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/Backtests/market-study")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(args.out / "predictions.csv")
    table = pd.DataFrame(row for task in ("moneyline", "total") for row in effects(frame, task))
    table.to_csv(args.out / "effects.csv", index=False)
    path = args.out / "market-heatmap.html"
    path.write_text(render(table))
    print(path)
    if args.show:
        import webbrowser
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
