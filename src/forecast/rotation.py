"""NBA rotation features for the moneyline and totals models.

Use only validated box scores on earlier Eastern dates. The archive was
recovered later, so these are reconstructed histories. They do not certify
what was available at decision time. Live inference must separately enforce
receipt cutoffs (see Players.ingest.history_before) and use pre-tip reports.
"""
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import date
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.Players import store
from src.Players.identity import team_id

GROUPS = {
    "Rotation coverage": ["rot_covered", "rot_coverage_gap"],
    "Rotation continuity": ["rot_overlap", "rot_top5_share"],
    "Player workload": ["rot_minutes_yesterday", "rot_minutes_4d"],
    "Player production": ["rot_creation", "rot_true_shooting", "rot_turnovers", "rot_plus_minus"],
    "Role changes": ["rot_creation_shift", "rot_plus_minus_shift"],
}
COLUMNS = [name for group in GROUPS.values() for name in group]

# The final marker is written atomically with player rows after the NBA team
# and player feeds reconcile. Ignore unmatched rows and other providers.
def prior_games(rows, path, fields, add, observed):
    """Advance verified team history before each target day, preserving input order."""
    if rows.empty or path is None or not Path(path).is_file():
        return
    days = [day.toordinal() for day in pd.to_datetime(rows.Date).dt.date]
    identify = lru_cache(None)(team_id)
    home, away = rows.Home.tolist(), rows.Away.tolist()
    # Only internal column lists are interpolated. Live rows also require receipt.
    query = f"""SELECT GAME_DATE, GAME_ID, TEAM_ID, SEASON, PLAYER_ID, MIN, PTS, FGA, FTA, {fields}
                FROM player_game_logs JOIN player_game_finals USING(game_id)
                WHERE SOURCE='nba' AND GAME_DATE < ?"""
    params = [date.fromordinal(max(days)).isoformat()]
    if observed is not None:
        query += " AND FETCHED_AT <= ?"
        params.append(store.timestamp(observed))
    query += " ORDER BY GAME_DATE, GAME_ID, TEAM_ID, PLAYER_ID"
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        logs = groupby(db.execute(query, params), key=lambda row: row[:4])
        upcoming = next(logs, None)
        for i in sorted(range(len(rows)), key=days.__getitem__):
            day = days[i]
            while upcoming and date.fromisoformat(upcoming[0][0]).toordinal() < day:
                add(*upcoming)
                upcoming = next(logs, None)
            yield i, day, identify(home[i]), identify(away[i])


def _shares(games):
    """Average normalized minutes. Overtime games get the same weight as others."""
    weights = Counter()
    for _, _, minutes in games:
        total = sum(minutes.values())
        for pid, value in minutes.items():
            weights[pid] += value / total
    return weights


class _History:
    def __init__(self, rounded_transfers):
        self.rounded_transfers = rounded_transfers
        self.games = defaultdict(lambda: deque(maxlen=13))
        self.last_team = {}
        self.minutes = defaultdict(lambda: deque(maxlen=4))
        self.stats = defaultdict(lambda: np.zeros(6))
        self.league = defaultdict(lambda: np.zeros(6))

    def add(self, key, players):
        game_date, _, tid, season = key
        day = date.fromisoformat(game_date).toordinal()
        minutes = {}
        for _, _, _, _, pid, played, pts, fga, fta, ast, turnovers, margin in players:
            # The league rounds short appearances down to zero. A new team
            # still supersedes the old one, without creating playing time.
            if played > 0 or self.rounded_transfers:
                self.last_team[pid] = tid
            if played <= 0:
                continue
            minutes[pid] = played
            self.minutes[pid].append((day, played))
            totals = (played, pts, fga + .44 * fta, ast, turnovers, margin)
            self.stats[season, pid] += totals
            self.league[season] += totals
        if minutes:
            self.games[tid].append((day, season, minutes))

    def project(self, tid, day):
        """Estimate the current mix from three prior rotations against up to ten older ones."""
        recent = self.games[tid]
        if not recent or day - recent[-1][0] > 14:
            return None
        season = recent[-1][1]
        history = [g for g in recent if g[1] == season and day - g[0] <= 45]
        if len(history) < 5:
            return None
        new, old = _shares(history[-3:]), _shares(history[:-3])
        ids = sorted(new.keys() | old.keys())
        # A later, already observed appearance elsewhere retires a player
        # from the projected rotation. No target game's roster is consulted.
        weights = np.array([new[p] if self.last_team[p] == tid else 0. for p in ids])
        if np.count_nonzero(weights) < 5:
            return None
        weights /= weights.sum()
        prior = np.array([old[p] for p in ids]) / len(history[:-3])
        shift = weights - prior
        yesterday = four_days = 0.
        for pid, share in zip(ids, weights):
            for when, played in self.minutes[pid]:
                age = day - when
                if age == 1:
                    yesterday += share * played
                if age <= 4:
                    four_days += share * played

        # Shrink each player's per-minute rates toward the season-to-date
        # league average with a 240-minute prior. Keep raw plus/minus separate
        # as a noisy lineup signal. It cannot isolate individual causal impact.
        league = self.league[season]
        totals = np.array([self.stats[season, pid] for pid in ids])
        mins, points, shots, assists, turnovers, _ = (totals + 240 * league / league[0]).T
        creation = 36 * (points + 2 * assists) / mins
        margin = 36 * totals[:, 5] / (mins + 240)
        shooting = .5 * (weights @ (points / mins)) / max(weights @ (shots / mins), 1e-8)
        return np.array([
            np.minimum(weights, prior).sum(), np.sort(weights)[-5:].sum(),
            yesterday, four_days,
            weights @ creation, shooting, weights @ (36 * turnovers / mins), weights @ margin,
            shift @ creation, shift @ margin,
        ])


def build_rotation(rows, path=store.DB_PATH, *, observed=None, totals=False, rounded_transfers=True):
    """Return home-minus-away estimates, explicit coverage flags and group names.

    Neutralize all comparisons when one team lacks a usable history. The two
    coverage flags distinguish both covered, neither covered and either side.
    An absent optional database yields no coverage without creating any files.
    """
    groups = {k: list(cols) for k, cols in GROUPS.items()}
    if totals:
        groups["Rotation totals"] = [col + "_sum" for col in COLUMNS[2:]]
    columns = [col for group in groups.values() for col in group]
    values = np.zeros((len(rows), len(columns)))
    history = _History(rounded_transfers)
    for i, day, home, away in prior_games(rows, path, "AST, TOV, PLUS_MINUS", history.add, observed):
        h, a = history.project(home, day), history.project(away, day)
        values[i, 1] = int(h is not None) - int(a is not None)
        if h is not None and a is not None:
            values[i, 0] = 1.
            values[i, 2:len(COLUMNS)] = h - a
            if totals:
                values[i, len(COLUMNS):] = h + a
    if not np.isfinite(values).all():
        raise ValueError("Non-finite NBA rotation estimate")
    return pd.DataFrame(values, columns=columns, index=rows.index), groups
