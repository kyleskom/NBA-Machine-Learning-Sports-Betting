"""Retrospective player impact estimates from validated NBA game logs.

Whole-game minute mixtures cannot isolate substitution stints, coaching or
garbage time. Coefficients here describe associations with team point margins.
Historical final scores may have been retrieved after the forecast date.
"""
from collections import Counter, defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

from src.Players.identity import team_id
from src.Players.store import DB_PATH

GROUPS = {
    "Impact coverage": ["impact_covered", "impact_support_gap"],
    "Player impact": ["impact_margin", "impact_change"],
    "Bench and replacement": ["impact_bench", "impact_dependency"],
}
COLUMNS = [column for group in GROUPS.values() for column in group]
HALF_LIFE = 270  # Calendar days
HORIZON = 3 * 365
PENALTY = 40.

LOGS = """
    SELECT l.GAME_DATE, l.GAME_ID, l.SEASON, f.overtimes, l.TEAM_ID,
           l.HOME_AWAY, l.PLAYER_ID, l.MIN, l.PTS
      FROM player_game_logs l JOIN player_game_finals f ON f.game_id = l.GAME_ID
     WHERE l.SOURCE = 'nba' AND l.GAME_DATE < ? AND COALESCE(l.DID_NOT_PLAY, 0) = 0
     ORDER BY l.GAME_DATE, l.GAME_ID, l.PLAYER_ID
"""


@dataclass
class _Archive:
    dates: np.ndarray
    margins: np.ndarray
    exposures: csr_matrix
    player_counts: list
    rotations: list


def _read(path, last):
    """Build one sparse signed minute-exposure row per game, ordered by date."""
    ids = {}
    dates, margins, player_counts, rotations = [], [], [], []
    data, columns, ptr = [], [], [0]
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        cursor = con.execute(LOGS, (last.isoformat(),))
        for (day, _, season, overtime), rows in groupby(cursor, key=lambda r: r[:4]):
            squads, locations = defaultdict(dict), {}
            rounded = defaultdict(list)
            margin = 0.
            for _, _, _, _, tid, location, pid, minutes, score in rows:
                locations[location] = tid
                margin += score if location == "HOME" else -score
                if minutes > 0:
                    squads[tid][pid] = minutes
                elif minutes == 0 and pid in ids:
                    # Official appearances can round to zero. A known player's
                    # new affiliation still retires minutes with a former team.
                    rounded[tid].append(ids[pid])
            if (set(locations) != {"HOME", "AWAY"} or len(squads) != 2
                    or any(len(players) < 5 for players in squads.values())):
                continue
            rotation = {}
            for side, sign in (("HOME", 1), ("AWAY", -1)):
                tid = locations[side]
                minutes = squads[tid]
                # Normalize each team independently to five full-game slots.
                scale = 5. / sum(minutes.values())
                shares = {ids.setdefault(pid, len(ids)): m * scale for pid, m in minutes.items()}
                columns.extend(shares)
                data.extend(sign * value for value in shares.values())
                # Keep zero-minute appearances out of the regression matrix.
                shares.update(dict.fromkeys(rounded[tid], 0.))
                rotation[tid] = shares
            ptr.append(len(data))
            player_counts.append(len(ids))
            dates.append(date.fromisoformat(day).toordinal())
            margins.append(margin * 48 / (48 + 5 * overtime))
            rotations.append((season, rotation))
    matrix = csr_matrix((data, columns, ptr), shape=(len(dates), len(ids)), dtype=float)
    return _Archive(np.array(dates), np.array(margins), matrix, player_counts, rotations)


def _fit(archive, monday):
    """Ridge regression through Sunday with an unpenalized home intercept."""
    lo, hi = np.searchsorted(archive.dates, [monday - HORIZON, monday])
    if lo == hi:
        return np.zeros(0), np.zeros(0)
    # Future players cannot affect dimensions or the numerical solve.
    n = archive.player_counts[hi - 1]
    x = archive.exposures[lo:hi, :n]
    transpose = x.T
    weights = np.exp2((archive.dates[lo:hi] - monday) / HALF_LIFE)
    normalized = weights / weights.sum()

    def centered(v):
        # Partial out the weighted mean, equivalent to fitting home advantage.
        return weights * (v - normalized @ v)

    def multiply(beta):
        return transpose @ centered(x @ beta) + PENALTY * beta

    operator = LinearOperator((n, n), matvec=multiply, dtype=float)
    target = transpose @ centered(archive.margins[lo:hi])
    beta, code = cg(operator, target, rtol=1e-7, atol=1e-10, maxiter=100)
    if code:
        raise ValueError("Player impact regression did not converge")
    # Descriptive exposure coverage. Correlated teammates reduce effective
    # information, so this diagonal approximation is not a confidence interval.
    support = x.power(2).T @ weights
    return beta, support / (support + PENALTY)


def _project(recent, team, last_team, day, beta, support):
    if not recent or day - recent[-1][0] > 14:
        return None
    season = recent[-1][1]
    games = [minutes for played, key, minutes in recent if key == season and day - played <= 45]
    if len(games) < 5:
        return None

    def rating(pid):
        return beta[pid] if pid < len(beta) else 0.

    # Average the last three game allocations. Once a player has appeared
    # elsewhere, reallocate that player's projected minutes to this roster.
    weights = Counter()
    for game in games[-3:]:
        weights.update({pid: share for pid, share in game.items() if share > 0 and last_team[pid] == team})
    if len(weights) < 5:
        return None
    ids = sorted(weights, key=lambda p: (-weights[p], p))
    minutes = np.array([weights[p] for p in ids])
    minutes *= 5 / minutes.sum()
    # Cap each projection at one full game and preserve all five positions.
    for i in range(len(minutes) - 1):
        if minutes[i] <= 1.:
            break
        minutes[i] = 1.
        minutes[i + 1:] *= (4 - i) / minutes[i + 1:].sum()

    values = np.array([rating(p) for p in ids])
    depth = sum(m * support[p] for p, m in zip(ids, minutes) if p < len(support)) / 5
    margin = minutes @ values
    prior = sum(share * rating(p) for game in games[:-3] for p, share in game.items()) / (len(games) - 3)
    # The bench is everyone outside the top five by projected minutes.
    # For a five-player sample the fallback is a zero-rated league prior.
    bench = np.average(values[5:], weights=minutes[5:]) if minutes[5:].sum() > 0 else 0.
    dependency = max(0., np.max(minutes[:5] * (values[:5] - bench)))
    return np.array([depth, margin, margin - prior, bench, dependency])


def build_impact(rows, path=DB_PATH):
    """Return home-minus-away projections and a joint coverage flag.

    Weekly ratings use games strictly before Monday. Minute projections update
    daily from earlier dates, including games missing from the odds archive.
    The target game's roster, outcomes and minutes are never used.
    """
    groups = {k: list(v) for k, v in GROUPS.items()}
    values = np.zeros((len(rows), len(COLUMNS)))
    if rows.empty or path is None or not Path(path).is_file():
        return pd.DataFrame(values, index=rows.index, columns=COLUMNS), groups
    dates = pd.to_datetime(rows.Date).dt.date.tolist()
    archive = _read(path, max(dates))
    history = defaultdict(lambda: deque(maxlen=13))
    last_team = {}
    homes, aways = rows.Home.tolist(), rows.Away.tolist()
    week = None
    j = 0
    for i in sorted(range(len(rows)), key=dates.__getitem__):
        day = dates[i].toordinal()
        monday = day - dates[i].weekday()
        if monday != week:
            beta, support = _fit(archive, monday)
            week = monday
        while j < len(archive.dates) and archive.dates[j] < day:
            season, rotations = archive.rotations[j]
            for team, minutes in rotations.items():
                history[team].append((archive.dates[j], season, minutes))
                last_team.update(dict.fromkeys(minutes, team))
            j += 1
        if not len(beta):
            continue
        h, a = team_id(homes[i]), team_id(aways[i])
        home = _project(history[h], h, last_team, day, beta, support)
        away = _project(history[a], a, last_team, day, beta, support)
        if home is not None and away is not None:
            values[i, 0] = 1.
            values[i, 1:] = home - away
    if not np.isfinite(values).all():
        raise ValueError("Non-finite player impact estimate")
    return pd.DataFrame(values, index=rows.index, columns=COLUMNS), groups
