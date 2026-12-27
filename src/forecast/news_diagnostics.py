"""Diagnose the prior paired Keras experiment. No candidate selection or live use."""
import numpy as np
import pandas as pd

from . import (ROOT, closing_study, ensemble, late_lineups, lineup_study, neural,
               research, study, tuning)
from .train import KEY, split

FOLDS = lineup_study.TEST
COLUMNS = late_lineups.COLUMNS
MODEL = "n24x8"


def with_mask(rows, frame):
    """Score actual news and a raw no-change vector in the same held-out batch."""
    if list(frame.columns[-len(COLUMNS):]) != COLUMNS:
        raise ValueError("Late features must be the final inputs in schema order")
    params = neural.CONFIGS[MODEL]
    folds = []
    for year in (min(FOLDS) - 1, *FOLDS):
        past, future = split(rows, year)
        train, held = frame.loc[past].to_numpy(float), frame.loc[future].to_numpy(float)
        masked = held.copy()
        masked[:, -len(COLUMNS):] = 0
        inputs = np.vstack([held, masked])
        offsets = np.tile(rows.fair.loc[future].to_numpy(float), 2)
        members = []
        for seed in range(params["seed"], params["seed"] + ensemble.MEMBERS):
            p = neural.predict_variant(train, rows.loc[past, "Home-Team-Win"].to_numpy(float), inputs,
                                       rows.fair.loc[past].to_numpy(float), offsets,
                                       dict(params, seed=seed), regression=True)
            members.append(np.clip(p, 1e-6, 1 - 1e-6))
        p, masked_p = np.split(np.mean(members, axis=0), 2)
        folds.append(pd.DataFrame({"changes": p, "masked": masked_p}, index=frame.index[future]))
    return pd.concat(folds)


def apply_frozen(rows, raw, mappings):
    """Use a fixed earlier calibration map for each season, including masked scores."""
    years = study.years_for(rows.loc[raw.index])
    parts = []
    for year in FOLDS:
        held = raw[years == year]
        parts.append(pd.Series(ensemble.calibrated(held, mappings[str(year)]), index=held.index))
    return pd.concat(parts)


def stages(rows, blocks):
    """One ordered decomposition, with the same five seeds and price rule throughout.

    Zeros measures the effect of changing input width. Refit uses the news-trained
    network (including its normalization) at raw zero deltas and the control's
    Platt map. Masked switches only the calibration. Changes reveals the actual
    deltas. Switching the order may allocate threshold crossings differently.
    """
    def calibrated(raw):
        return ensemble.walk_forward(rows, rows["Home-Team-Win"], raw, FOLDS)

    def fit(group):
        members = lineup_study.fit_members(rows, blocks[group], "neural", MODEL, group, FOLDS)
        return calibrated(members.mean(axis=1))

    early, _ = fit("early")
    zeros, control_maps = fit("zeros")
    raw = with_mask(rows, blocks["changes"])
    actual, maps = calibrated(raw.changes)
    return pd.DataFrame(dict(early=early, zeros=zeros,
                             refit=apply_frozen(rows, raw.masked, control_maps),
                             masked=apply_frozen(rows, raw.masked, maps), changes=actual))


def support(rows, news):
    """Reconstruct train-only Keras centering/scaling and measure held-out tails."""
    records, extremes = [], []
    for year in FOLDS:
        past, future = split(rows, year)
        train = news.loc[past].astype("float32").astype(float)
        held = news.loc[future]
        variance = train.var(ddof=0)
        z = ((held - train.mean()) / np.sqrt(variance.mask(variance < 1e-12, 1.))).abs()
        extremes.append(z.max(axis=1))
        error = rows.loc[past, "Home-Team-Win"] - rows.fair[past]
        records.append(pd.DataFrame(dict(
            year=year, train=len(train), nonzero=train.ne(0).sum(), mean=train.mean(),
            sd=np.sqrt(variance), residual_corr=train.corrwith(error),
            held=len(z), held_nonzero=held.ne(0).sum(), above_three_sd=z.gt(3).sum(),
            max_abs_z=z.max(), outside_range=((held < train.min()) | (held > train.max())).sum())))
    return pd.concat(records), pd.concat(extremes)


def compare(rows, probabilities):
    """Account for every added and dropped pick along one specified intervention order."""
    if not rows.index.equals(probabilities.index):
        raise ValueError("Games and forecasts must align")
    details = rows[KEY + ["fair", "ML_Home", "ML_Away", "Home-Team-Win"]].copy()
    summary = []
    previous = None
    for stage, p in probabilities.items():
        ledger = tuning.tickets(rows, p, "moneyline", cap=np.inf)
        details = details.join(ledger[["pick", "probability", "units"]].add_prefix(stage + "_"))
        record = dict(stage=stage, **lineup_study.score(rows, p))
        if previous is not None:
            shifted = ledger.pick.ne(previous.pick)
            added = shifted & ledger.pick.ne("pass")
            dropped = shifted & previous.pick.ne("pass")
            change = (p - previous.probability).abs()
            record.update(added=added.sum(), added_units=ledger.units[added].sum(),
                          dropped=dropped.sum(), dropped_units=previous.units[dropped].sum(),
                          delta_units=(ledger.units - previous.units).sum(),
                          mean_abs_shift=change.mean(), max_abs_shift=change.max())
        summary.append(record)
        previous = ledger
    return pd.DataFrame(summary), details


def by_size(details):
    """Count decision changes separately on ordinary and large reported updates."""
    has_news = details[COLUMNS].ne(0).any(axis=1)
    shifts = details.direct_shift.abs()
    if shifts[~has_news].gt(1e-6).any():
        raise ValueError("No-change games differ under the inference mask")
    size = np.select([~has_news, details.max_abs_z.gt(3)], ["unchanged", "over_3_sd"], default="within_3_sd")
    flips = details.changes_pick.ne(details.masked_pick)
    return details.assign(size=size, flips=flips, shifts=shifts).groupby("size").agg(
        games=("Date", "size"), direct_flips=("flips", "sum"), mean_abs_shift=("shifts", "mean"),
        max_abs_shift=("shifts", "max"), max_abs_z=("max_abs_z", "max"),
        **{c: (c, "sum") for c in details if c.endswith("_units")})


def main():
    out = ROOT / "Data/Backtests/news-diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    rows, x = research.frozen()
    blocks = closing_study.updates(closing_study.adjusted(x), late_lineups.load(rows), COLUMNS)
    news = blocks["changes"][COLUMNS]
    rows = rows.loc[news.index]
    coverage, extremes = support(rows, news)
    coverage.to_csv(out / "support.csv", index_label="feature")
    probabilities = stages(rows, blocks)
    summary, details = compare(rows.loc[probabilities.index], probabilities)
    summary.to_csv(out / "effects.csv", index=False)
    details = details.join(news).assign(max_abs_z=extremes,
                                        direct_shift=probabilities.changes - probabilities.masked)
    details.to_csv(out / "games.csv", index=False)
    by_size(details).to_csv(out / "groups.csv")
    fields = KEY + ["ML_Home", "ML_Away", "masked_pick", "changes_pick", "masked_units", "changes_units",
                    "max_abs_z", "direct_shift"]
    details.loc[details.masked_pick != details.changes_pick, fields].to_csv(out / "flips.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
