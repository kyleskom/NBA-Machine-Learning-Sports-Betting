"""Paired, season-forward evaluation of player, possession and report features."""
import numpy as np
import pandas as pd
from scipy.special import expit

from . import study, tuning
from .features import TEAM
from .train import KEY, metrics

# Previous study winners, fixed independently of the new feature comparisons.
SETTINGS = {"moneyline": ("ridge-2000", "xgb-4", "nn-n32x12"),
            "total": ("ridge-5000", "xgb-6", "nn-n8")}


def features_for(task, blocks):
    if task not in SETTINGS:
        raise ValueError("Unknown task")
    frames, groups = [], {}
    for frame, mapping in blocks:
        for name, columns in mapping.items():
            cols = [c for c in columns if c.endswith("_sum") == (task == "total")]
            if not cols:
                continue
            if name in groups:
                raise ValueError("Duplicate group")
            groups[name] = cols
            frames.append(frame[cols])
    result = pd.concat(frames, axis=1)
    if result.columns.duplicated().any() or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid extra features")
    return result, groups


def paired(y, before, after, dates, draws=3000):
    """Positive gain means the expanded model scored better."""
    def loss(p):
        p = np.clip(np.asarray(p), 1e-12, 1 - 1e-12)
        return -np.where(np.asarray(y), np.log(p), np.log1p(-p))
    gain = loss(before) - loss(after)
    hits = ((np.asarray(after) >= .5) == np.asarray(y)).astype(int)
    hits -= ((np.asarray(before) >= .5) == np.asarray(y)).astype(int)
    result = dict(gain=gain.mean(), accuracy_gain=hits.mean())
    if draws:
        by_day = pd.DataFrame(dict(loss=gain, hits=hits, n=1)).groupby(np.asarray(dates)).sum().to_numpy()
        rng = np.random.default_rng(711)
        samples = rng.integers(len(by_day), size=(draws, len(by_day)))
        totals = by_day[samples].sum(axis=1)
        for i, name in enumerate(("gain", "accuracy_gain")):
            result[name + "_low"], result[name + "_high"] = np.quantile(
                totals[:, i] / totals[:, 2], [.025, .975])
    return result


def scores(rows, y, estimates, references, task, years):
    """Preserve comparators and all variants, including harmful additions."""
    table = []
    dates = study.years_for(rows)
    for period, blocks in [("development", study.DEV), ("later", study.TEST),
                           *((year, [year]) for year in years)]:
        idx = estimates.index[dates.loc[estimates.index].isin(blocks)]
        if not len(idx):
            continue
        sample = rows.loc[idx]
        for name, reference in references.items():
            p = estimates.loc[idx, name]
            base = estimates.loc[idx, reference]
            deltas = paired(y.loc[idx], base, p, sample.Date,
                            3000 if period in ("development", "later") and name != reference else 0)
            bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
            error = (p - y.loc[idx]).groupby(bins, observed=True).sum().abs().sum() / len(p)
            table.append(dict(task=task, period=period, model=name, reference=reference,
                              **metrics(y.loc[idx], p), calibration_error=error, **deltas))
    return pd.DataFrame(table)


def compare(rows, x, task, base, extra, groups, *, reports=False):
    if not rows.index.is_unique or any(not rows.index.equals(frame.index) for frame in (base, extra, x)):
        raise ValueError("Misaligned feature rows")
    expanded = pd.concat([base, extra], axis=1)
    if expanded.columns.duplicated().any() or not np.isfinite(expanded.to_numpy()).all():
        raise ValueError("Invalid paired features")
    y, offsets, eligible = tuning.inputs(rows, x, task)
    years = study.TEST if reports else study.DEV + study.TEST
    years = [year for year in years if (eligible & (study.years_for(rows) == year)).any()]
    if not years:
        raise ValueError("No eligible test games")
    configs = {key: (params, fit) for _, key, params, fit in tuning.variants()}
    estimates, refs = {}, {}

    def run(name, inputs, key, ref=None, offset=offsets):
        params, model = configs[key]
        estimates[name] = pd.concat([tuning.predict_fold(rows, inputs, y, offset, eligible,
                                                         year, params, model) for year in years])
        refs[name] = ref or name

    keys = ["ridge-500"] if reports else SETTINGS[task]
    for key in keys:
        run(key, base, key)
        run(key + " expanded", expanded, key, key)
    for label, columns in groups.items():
        run("Add " + label, pd.concat([base, extra[columns]], axis=1), keys[0], keys[0])
    if not reports:
        # Exploratory second pass. Select only from prior out-of-fold scores.
        # All later blocks use the same frozen development selection.
        seasons = study.years_for(rows)
        filtered = []
        for year in years:
            train = estimates[keys[0]].index
            idx = train[seasons.loc[train] < min(year, study.TEST[0])]
            selected = []
            if len(idx):
                for label, columns in groups.items():
                    benefit = paired(y.loc[idx], estimates[keys[0]].loc[idx],
                                     estimates["Add " + label].loc[idx], rows.Date.loc[idx], draws=0)
                    if benefit["gain"] > 0:
                        selected.extend(columns)
            params, model = configs[keys[0]]
            filtered.append(tuning.predict_fold(rows, pd.concat([base, extra[selected]], axis=1),
                                                y, offsets, eligible, year, params, model))
        estimates["Prior gains only"] = pd.concat(filtered)
        refs["Prior gains only"] = keys[0]
    if task == "moneyline" and not reports:
        team = x[TEAM]
        clean = extra.drop(columns=groups["Possession vs market"])
        zero = pd.Series(0., index=rows.index)
        run("Team", team, "ridge-500", offset=zero)
        run("Team expanded", pd.concat([team, clean], axis=1), "ridge-500", "Team", zero)
        for prefix, name in [("impact_", "impact"), ("form_", "form"), ("poss_", "possessions")]:
            block = clean.filter(regex="^" + prefix)
            run("Team plus " + name, pd.concat([team, block], axis=1), "ridge-500", "Team", zero)
        # A game-wide check found some plus/minus totals inconsistent with the final margin.
        # Remove both raw plus/minus aggregates together, leaving the exposure model intact.
        run("Without raw plus-minus", expanded.drop(columns=["rot_plus_minus", "rot_plus_minus_shift"]),
            keys[0], keys[0] + " expanded")
    pred = pd.DataFrame(estimates)
    if pred.isna().any().any():
        raise ValueError("Inconsistent games between variants")
    control = "No vig" if task == "moneyline" else "50/50"
    pred[control] = expit(offsets.loc[pred.index])
    refs[control] = control
    report = scores(rows, y, pred, refs, task, years)
    return report, rows.loc[pred.index, KEY].assign(actual=y.loc[pred.index]).join(pred)
