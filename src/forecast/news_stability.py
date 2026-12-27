"""Repeat a four-by-five seed agreement test twice on the same fixed selections."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import ensemble, news_study, study, tuning
from .train import KEY

BLOCKS = 4
SIZE = BLOCKS * ensemble.MEMBERS


def agreement(ledger, votes):
    """Veto a pooled pick unless three of four smaller ensembles also pick that side."""
    if len(votes) != BLOCKS or any(not vote.index.equals(ledger.index) for vote in votes):
        raise ValueError("Expected four matching vote ledgers")
    support = sum(vote.pick.eq(ledger.pick).astype(int) for vote in votes)
    result = ledger.copy()
    veto = support.lt(3)
    result.loc[veto, "pick"] = "pass"
    result.loc[veto, ["units", "stressed"]] = 0.
    return result


def comparisons(rows, members, damped):
    if not members.columns.is_unique or members.shape[1] != SIZE:
        raise ValueError("Expected four disjoint seed groups")

    def predict(frame):
        p = news_study.estimate(rows, frame, damped)
        return tuning.tickets(rows.loc[p.index], p, "moneyline", cap=np.inf)

    blocks = [predict(members.iloc[:, i:i + ensemble.MEMBERS])
              for i in range(0, members.shape[1], ensemble.MEMBERS)]
    pooled = predict(members)
    return {**{f"block-{i}": b for i, b in enumerate(blocks, 1)}, "pooled": pooled,
            "agreement": agreement(pooled, blocks)}


def repeat(rows, members, damped):
    """Preserve the original run and challenge it with the next twenty seeds."""
    if not members.columns.is_unique or members.shape[1] != 2 * SIZE:
        raise ValueError("Expected two disjoint runs")
    for suffix, block in [("", members.iloc[:, :SIZE]), ("-repeat", members.iloc[:, SIZE:])]:
        for name, ledger in comparisons(rows, block, damped).items():
            yield name + suffix, ledger


def controls(choices):
    """Repeat every setting with its matched feature-width control."""
    other = {}
    for family, selected in choices.items():
        other[family] = {}
        for method, name in selected.items():
            _, key, group, calibration = name.split("/")
            control = news_study.MODELS[family].CONTROLS[group]
            other[family][method] = "/".join([family, key, control, calibration])
    return other


def run(rows, frames, choices, out, prefix="repeat"):
    records, decisions = [], []
    for family, selected in choices.items():
        for method, name in selected.items():
            _, key, group, calibration = name.split("/")
            print("Refitting", name, flush=True)
            members = news_study.MODELS[family].fit_members(
                rows, frames[family], key, group, news_study.DEV + news_study.TEST, count=2 * SIZE)
            for strategy, ledger in repeat(rows, members, calibration == "damped"):
                label = dict(label=family + "/" + method, strategy=strategy)
                sample = rows.loc[ledger.index]
                capped = tuning.tickets(sample, ledger.probability, "moneyline")
                ledger = ledger.assign(capped=capped.stressed.where(ledger.pick.ne("pass"), 0.))
                decisions.append(sample[KEY + ["ML_Home", "ML_Away", "Home-Team-Win"]].join(ledger).assign(**label))
                for period, group_ledger in news_study.years(rows, ledger):
                    stats = study.summary(rows.loc[group_ledger.index], group_ledger.assign(stressed=group_ledger.units),
                                          5000 if period == "later" else 0)
                    cap = group_ledger.capped
                    records.append(dict(**label, period=period, **stats, capped_bets=cap.ne(0).sum(),
                                        capped_units=cap.sum(), capped_floor=cap.sum() - max(0, cap.max())))
    pd.concat(decisions).to_csv(out / f"{prefix}-decisions.csv", index=False)
    results = pd.DataFrame(records)
    results.to_csv(out / f"{prefix}.csv", index=False)
    print(results[results.period.eq("later")][["label", "strategy", "bets", "wins", "units", "without_best",
                                               "capped_units", "capped_floor"]].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=news_study.OUT)
    out = parser.parse_args().out
    manifest = json.loads((out / "selection.json").read_text())
    if manifest["settings"] != {f: m.CONFIGS for f, m in news_study.MODELS.items()}:
        raise ValueError("Model settings have changed. Rerun the development study first.")
    rows, frames = news_study.paired_inputs()
    run(rows, frames, manifest["choices"], out)
    run(rows, frames, controls(manifest["choices"]), out, prefix="controls")


if __name__ == "__main__":
    main()
