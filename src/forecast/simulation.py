"""Seeded, pregame NBA possession simulations. No odds or target scores as inputs."""
from hashlib import blake2b

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.Players.store import DB_PATH
from .possessions import build_possessions

DRAWS = 2048
SIDE = ["sim_margin", "sim_margin_sd", "sim_home", "sim_overtime"]
TOTAL = ["sim_points", "sim_points_sd", "sim_overtime", "sim_pace"]


def rotations(players, rng, draws):
    """Draw availability and minutes, with any unfilled slots assigned to neutral depth."""
    p, mean, sd, cap = players[["play_probability", "conditional_minutes", "conditional_sd",
                                "minute_cap"]].to_numpy(float).T
    if (not np.isfinite([p, mean, sd, cap]).all() or np.any((p < 0) | (p > 1)) or
            np.any((cap < 0) | (cap > 48)) or np.any(sd < 0)):
        raise ValueError("Invalid player distribution")
    active = rng.random((draws, len(p))) < p
    weights = np.maximum(rng.normal(mean, sd, active.shape), 0.) * active
    # Redistribute excess from capped players while keeping absentees at zero.
    minutes = np.zeros_like(weights)
    for _ in range(len(p)):
        left = 240 - minutes.sum(axis=1, keepdims=True)
        if not ((left > 1e-7) & (weights.sum(axis=1, keepdims=True) > 0)).any():
            break
        minutes += np.minimum(cap - minutes, weights * left / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9))
        weights[minutes >= cap - 1e-9] = 0.
    return minutes


def _rates(players, efficiency, rng, draws):
    minutes = rotations(players, rng, draws)
    # Creation includes assisted baskets and overlaps teammates. Credit only a
    # quarter of the projected change, relative to neutral replacement minutes.
    delta = minutes - players.baseline.to_numpy(float)
    shift = np.sum(delta * (players.creation.to_numpy(float) - .7), axis=1)
    rate = np.clip((efficiency + .25 * shift) / 100, .75, 1.55)
    triples = np.clip(.36 * np.sum(minutes * players.perimeter.to_numpy(float), axis=1) / 100, .07, .21)
    return rate, triples


def _points(rng, counts, rate, triples):
    """Multinomial 0/1/2/3 points per trip, integrated without a draws × trips array."""
    # P(1) fixed, P(3) from rotation, P(2) solves E[points] = rate.
    ones = .06
    twos = (rate - 3 * triples - ones) / 2
    three = rng.binomial(counts, triples)
    one = rng.binomial(counts - three, ones / (1 - triples))
    two = rng.binomial(counts - three - one, twos / (1 - triples - ones))
    return 3 * three + one + 2 * two


def simulate(key, matchup, home, away, draws=DRAWS):
    """Sample shared pace and overtime until a winner, keyed independently per game."""
    h, a, tempo = matchup
    if draws < 1 or not np.isfinite(matchup).all() or min(h, a, tempo) <= 0:
        raise ValueError("Missing prior matchup history or invalid draw count")
    seed = int.from_bytes(blake2b(str(key).encode(), digest_size=8).digest(), "big")
    rng = np.random.default_rng(seed)
    host, visitor = _rates(home, h, rng, draws), _rates(away, a, rng, draws)
    pace = rng.normal(tempo, 5., draws).round().clip(60, 150).astype(int)
    hp, ap = _points(rng, pace, *host), _points(rng, pace, *visitor)
    tied = hp == ap
    overtime = tied.mean()
    while tied.any():
        trips = np.rint(pace[tied] * 5 / 48).astype(int)
        hp[tied] += _points(rng, trips, *(x[tied] for x in host))
        ap[tied] += _points(rng, trips, *(x[tied] for x in visitor))
        tied = hp == ap
    margin, total = hp - ap, hp + ap
    return dict(sim_home=((margin > 0).sum() + .5) / (draws + 1), sim_margin=margin.mean(),
                sim_margin_sd=margin.std(), sim_points=total.mean(), sim_points_sd=total.std(),
                sim_overtime=overtime, sim_pace=pace.mean()), total


def build(rows, players, path=DB_PATH, draws=DRAWS, *, observed=None):
    """Only the separate over/push evaluation reads the archived total."""
    matchups, _ = build_possessions(rows, path, matchup=True, observed=observed)
    squads = {key: group for key, group in players.groupby(["Date", "team"], sort=False)}
    results = []
    for game, ratings in zip(rows.itertuples(), matchups.to_numpy(), strict=True):
        key = (game.Date, team_id(game.Home), team_id(game.Away))
        sides = [squads[game.Date, team] for team in key[1:]]
        values, total = simulate(key, ratings, *sides, draws)
        if hasattr(game, "OU") and pd.notna(game.OU):
            values["sim_over"] = ((total > game.OU).sum() + .5) / ((total != game.OU).sum() + 1)
            values["sim_push"] = (total == game.OU).mean()
        results.append(values)
    return pd.DataFrame(results, index=rows.index)
