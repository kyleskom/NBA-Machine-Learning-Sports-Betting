"""Show the late-injury study's season returns with and without price stress."""
import argparse
from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.forecast.news_study import COLD, DEV, OUT, TEST
from src.forecast import ROOT
from src.forecast.study import years_for
from src.forecast.train import KEY

SCENARIOS = {
    "units": ("Posted prices", "bets"),
    "without_best": ("Remove the largest win in each period", "bets"),
    "capped_units": ("Cap at +400 and reduce winning profits by 1%", "capped_bets"),
    "capped_floor": ("Apply the cap, payout cut and largest-win removal", "capped_bets"),
}


def table(frame, metric):
    periods = [str(y) for y in (COLD, *DEV, *TEST)] + ["later"]
    titles = ["Cold start", "Development", "Development", "Later", "Partial", "2025 + 2026"]
    names = [f"{y}–{str(y + 1)[-2:]}" for y in (COLD, *DEV, *TEST)] + ["Later combined"]
    headings = "".join(f"<th>{n}<small>{t}</small></th>" for n, t in zip(names, titles, strict=True))
    result = [f'<div class="scroll"><table><thead><tr><th>Model / rule</th>{headings}</tr></thead><tbody>']
    for name, block in frame.groupby("label", sort=False):
        result.append(f'<tr><th scope="row">{escape(name)}</th>')
        for row in block.set_index("period").loc[periods].itertuples():
            bets = getattr(row, SCENARIOS[metric][1])
            value = getattr(row, metric)
            if not bets:
                result.append('<td>—<small>No bets</small></td>')
                continue
            color = "0,151,109" if value > 0 else "215,69,41"
            alpha = min(.48, abs(value) / 50)
            result.append(f'<td style="background:rgba({color},{alpha:.3f})">{value:+.2f}'
                          f'<small>{int(bets)} picks</small></td>')
        result.append("</tr>")
    return "".join(result) + "</tbody></table></div>"


def paired(late, reference):
    """Resample entire dates, keeping same-day tickets and both model arms together."""
    keys = KEY + ["label", "strategy"]
    fields = keys + ["ML_Home", "ML_Away", "Home-Team-Win"]
    if late.duplicated(keys).any() or not late[fields].equals(reference[fields]):
        raise ValueError("Expected identical priced games in both runs")
    keep = years_for(late).isin(TEST) & late.strategy.str.startswith(("agreement", "pooled"))
    comparison = late.assign(delta=late.units - reference.units, flipped=late.pick.ne(reference.pick))
    rows = []
    for (name, strategy), sample in comparison[keep].groupby(["label", "strategy"]):
        daily = sample.groupby("Date").delta.sum().to_numpy()
        draws = np.random.default_rng(42).choice(daily, (5000, len(daily))).sum(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        rows.append(dict(label=name, strategy=strategy, changed=sample.flipped.sum(), units=sample.units.sum(),
                         control=reference.loc[sample.index, "units"].sum(), difference=sample.delta.sum(),
                         low=low, high=high))
    return pd.DataFrame(rows)


def render(evaluation, repeated, controls):
    template = Path(__file__).with_name("feature_heatmap.html").read_text().split("<body>")[0]
    output = [template.replace("NBA forecast feature study", "Late NBA injury news"),
              """<body><h1>Do late injury updates hold up?</h1>
              <p>Net simulated units, risking one per pick. Green shows gains and red shows losses.
              Compare each model with its second set of 20 seeds on the same games.
              The first season has no prior calibration. The partial season has only 68 games.
              Historical prices have unverified timing.</p>
              <p><label>Stress test <select onchange="document.querySelectorAll('section').forEach(
              el => el.hidden = el.id !== this.value)">"""]
    for key, (title, _) in SCENARIOS.items():
        output.append(f'<option value="{key}">{title}</option>')
    output.append("</select></label></p>")
    subset = repeated[repeated.strategy.str.startswith(("agreement", "pooled"))].copy()
    subset["label"] = subset.label + " / " + subset.strategy
    baseline = controls.loc[subset.index].copy()
    baseline["label"] = subset.label
    for key, (title, _) in SCENARIOS.items():
        hidden = "" if key == "units" else " hidden"
        output.append(f'<section id="{key}"{hidden}><h2>{title}</h2>')
        output.append("""<p>Standard ranks by the weaker development season after payout stress and removing
        its biggest win. Robust also considers the +400 cap. Pooled averages 20 seeds.
        Agreement keeps a pick if at least three of four five-seed groups concur.
        Repeat uses the next 20 seeds. Pick counts precede largest-win removal.</p>""")
        output.append(table(subset, key))
        output.append("""<details><summary>Matched controls without injury revisions</summary>
        <p>Each control uses the same seeds, settings, feature count and rule as its row above.
        Added columns are set to zero.</p>""")
        output.append(table(baseline, key) + "</details>")
        output.append("""<h2>Original five-seed comparison</h2><p>Early uses the afternoon report.
        Changes adds six raw updates. Control matches the selected model's input width.
        Protected keeps afternoon predictions when news is unchanged. Blend averages both families.</p>""")
        output.append(table(evaluation, key) + "</section>")
    return "".join(output) + "</body></html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--bundled", action="store_true", help="Render the committed summaries without training")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "heatmap.html"
    runs = ["repeat", "controls"]
    source = ROOT / "docs/news-study" if args.bundled else args.out
    if not args.bundled:
        diff = paired(*(pd.read_csv(source / f"{name}-decisions.csv", float_precision="round_trip") for name in runs))
        diff.to_csv(args.out / "paired.csv", index=False)
    path.write_text(render(*(pd.read_csv(source / f"{name}.csv") for name in ["evaluation", *runs])),
                    encoding="utf-8")
    print(path)
    if args.show:
        import webbrowser
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
