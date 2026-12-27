"""Freeze the two adjusted moneyline ensembles and replay their feature schema live."""
from functools import partial
from hashlib import sha256

import numpy as np
import pandas as pd

from . import (availability, closing_study, dynamic_availability, ensemble, injuries,
               lineup_study, lineups, live, margins, player_models, research, simulation,
               underdogs)


def hashes(directory):
    return {str(path.relative_to(directory)): sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def train(directory):
    rows, x = research.frozen()
    features = closing_study.adjusted(x)
    labels = rows["Home-Team-Win"].astype(float)
    models = {}
    for family, (engine, key) in margins.ENGINES.items():
        members = lineup_study.fit_members(rows, features, family, key, "adjusted", lineup_study.TEST)
        p = members.mean(axis=1)
        params = engine.CONFIGS[key]
        seeds = list(members.columns)
        fit = partial(engine.predict_variant, regression=True)
        ensemble.save_members(features, labels, rows.fair, params, fit, directory / family, seeds)
        models[family] = dict(key=key, seeds=seeds, params=params,
                              platt=ensemble.fit_calibration(p, labels.loc[p.index]),
                              anchored=underdogs.fit(rows.fair.loc[p.index], p, labels.loc[p.index]))
    return dict(through=rows.Date.max(), games=len(rows), columns=list(features), models=models,
                data_sha256=sha256(research.ARCHIVE.read_bytes()).hexdigest(), files=hashes(directory))


def predict(directory, spec, features, fair):
    if features.attrs.get("feature_version", 1) != spec.get("feature_version", 1):
        raise ValueError("Incompatible forward feature version")
    if list(features) != spec["columns"] or not features.index.equals(fair.index):
        raise ValueError("Incompatible prospective features")
    x, offset = features.to_numpy(float), fair.to_numpy(float)
    predictions = {}
    for family, model in spec["models"].items():
        engine = margins.ENGINES[family][0]
        members = [engine.predict_saved(x, offset, directory / family / str(seed), regression=True)
                   for seed in model["seeds"]]
        p = np.clip(members, 1e-6, 1 - 1e-6).mean(axis=0)
        predictions[family + "-platt"] = ensemble.calibrated(p, model["platt"])
        predictions[family + "-anchored"] = underdogs.apply(offset, p, model["anchored"])
    return pd.DataFrame(predictions, index=features.index)


def inputs(games, day, path, observed, *, v2=None):
    """Use one price per game for all four forecasts. Exclude stale player histories."""
    if v2 is not None and (observed is None or v2.observed != observed):
        raise ValueError("Require a matching v2 receipt cutoff")
    extra, audit, _, _ = availability.build_reports(games, games, path, path, observed=observed)
    if extra.empty:
        return extra, audit
    board = [dict(home=row.Home, away=row.Away, fair=row.fair, total=None) for row in games.itertuples()]
    frame = live.match_frame(board, day, v2=v2).set_axis(games.index)
    for side in ("home", "away"):
        gap = audit[side + "_gap"].set_axis(frame.index)
        col = "Days-Rest-" + side.title()
        if v2 is not None:
            last = pd.to_datetime(frame[side.title() + "Previous"])
            actual = (pd.Timestamp(day) - last).dt.days
            audit.loc[gap.ne(actual).to_numpy(), "status"] = "unverified player history"
            continue
        audit.loc[(gap > frame[col]).to_numpy(), "status"] = "stale player history"
        # Verified player logs can be newer than the local odds and GP snapshots.
        frame[col] = frame[col].where(gap.isna() | (gap > frame[col]), gap)
    ready = games.loc[audit.status.eq("eligible").to_numpy()]
    if ready.empty:
        return pd.DataFrame(), audit
    players = dynamic_availability.build_distributions(ready, path, observed)
    # The registered v1 trial learned its rotation and lineup inputs with
    # only positive-minute appearances updating a player's current team.
    rounded_transfers = v2 is not None
    x = pd.concat([
        injuries.inputs(frame.loc[ready.index], extra.loc[ready.index], totals=False),
        player_models.history(ready, path, observed, rounded_transfers=rounded_transfers),
        dynamic_availability.aggregate(ready, players),
        simulation.build(ready, players, path, observed=observed),
        lineups.build_lineups(ready, path, observed=observed, rounded_transfers=rounded_transfers),
    ], axis=1)
    missing = x.index[(x.lineup_covered != 1) | (x.rot_covered != 1)]
    audit.loc[games.index.isin(missing), "status"] = "missing lineup history"
    result = closing_study.adjusted(x.drop(index=missing))
    if v2 is not None:
        result.attrs["feature_version"] = 2
    return result, audit
