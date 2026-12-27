"""Experimental player-minute projections from prior October-season folds."""
import numpy as np
import pandas as pd

from src.Players.identity import team_id
from . import study
from .availability import allocate
from .train import split

# Explicit whitelist. Team/player identifiers group rows, never enter the model.
FEATURES = ["baseline", "adjusted", "last", "recent", "average", "variability",
            "appearances", "status_weight", "out_minutes"]
PARAMS = dict(objective="reg:squarederror", max_depth=3, eta=.05, min_child_weight=40,
              reg_lambda=30., tree_method="hist", base_score=0., seed=42, nthread=1)
ROUNDS = 80


def _project(held, predictions):
    """Redistribute the whole team budget among eligible, already known players."""
    available = held.status_weight.to_numpy(float) > 0.
    caps = held.minute_cap.to_numpy(float) if "minute_cap" in held else np.full(len(held), 48.)
    if not np.isfinite(caps).all() or ((caps < 0) | (caps > 48)).any():
        raise ValueError("Invalid pregame minute cap")
    # Small positive floor allows a depth player to absorb leftover minutes
    # when every other candidate has reached the individual limit.
    weights = np.where(available, np.maximum(predictions, .01), 0.)
    minutes = np.zeros(len(held))
    for key, pos in held.groupby(["Date", "team"], sort=False).indices.items():
        projected = allocate(weights[pos], caps[pos] * available[pos])
        if projected is None or not np.isfinite(projected).all():
            raise ValueError(f"Cannot allocate 240 minutes for {key}")
        minutes[pos] = np.clip(projected, 0., caps[pos])
    return minutes


def fit_minutes(players, years=study.TEST):
    """Return held-out minutes in original row order, including zero for OUT.

    Each October refit uses only earlier dates. The model learns corrections
    to the pregame report rule. Existing roster membership and all features
    must have been frozen before merging the realized player minutes.
    """
    if players.empty:
        return pd.Series(index=players.index, dtype=float, name="minutes")
    keys = ["Date", "team", "pid"]
    if players[keys].isna().any().any() or players.duplicated(keys).any():
        raise ValueError("Expected unique, complete player keys")
    if not players.Date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Expected ISO game dates")
    x = players[FEATURES].to_numpy(float)
    if not np.isfinite(x).all() or not players.status_weight.between(0., 1.).all():
        raise ValueError("Invalid pregame player features")

    projected = np.zeros(len(players))
    selected = np.zeros(len(players), dtype=bool)
    for year in years:
        past, test = split(players, year)
        if not test.any():
            continue
        train = past & players.actual.notna() & (players.status_weight > 0)
        if not train.any():
            raise ValueError(f"No prior player observations for season {year}")
        target = players.loc[train, "actual"].to_numpy(float) - players.loc[train, "adjusted"].to_numpy(float)
        if not np.isfinite(target).all():
            raise ValueError("Missing prior minute targets")

        import xgboost as xgb

        data = xgb.DMatrix(x[train], label=target, nthread=1)
        model = xgb.train(PARAMS, data, num_boost_round=ROUNDS)
        held = players.loc[test]
        raw = held.adjusted.to_numpy(float) + model.inplace_predict(x[test])
        projected[test] = _project(held, raw)
        selected |= test.to_numpy()
    return pd.Series(projected[selected], index=players.index[selected], name="minutes")


def role_changes(rows, players, forecasts):
    """Aggregate out-of-fold minutes into pregame usage proxies, retaining all scheduled pairs."""
    local = players.loc[forecasts.index]
    delta = forecasts - local.baseline
    values = pd.DataFrame({"learned_creation": delta * local.creation,
                           "learned_perimeter": delta * local.perimeter,
                           "learned_depth": delta.where(local.baseline < 20, 0.)})
    team = values.groupby([local.Date, local.team]).sum()

    def side(column):
        idx = pd.MultiIndex.from_arrays([rows.Date, rows[column].map(team_id)])
        result = team.reindex(idx)
        result.index = rows.index
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("Missing team projection")
        return result

    home, away = side("Home"), side("Away")
    return pd.concat([home - away, (home + away).add_suffix("_sum")], axis=1)
