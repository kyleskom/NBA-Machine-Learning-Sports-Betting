"""Retrospective NBA rotation features for the moneyline study.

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
LOGS = """
    SELECT l.GAME_DATE, l.GAME_ID, l.TEAM_ID, l.SEASON, l.PLAYER_ID,
           l.MIN, l.PTS, l.FGA, l.FTA, l.AST, l.TOV, l.PLUS_MINUS
      FROM player_game_logs l JOIN player_game_finals f ON f.game_id = l.GAME_ID
     WHERE l.SOURCE = 'nba' AND l.GAME_DATE < ?
     ORDER BY l.GAME_DATE, l.GAME_ID, l.TEAM_ID, l.PLAYER_ID
"""


def _shares(games):
    """Average normalized minutes. Overtime games get the same weight as others."""
    weights = Counter()
    for _, _, minutes in games:
        total = sum(minutes.values())
        for pid, value in minutes.items():
            weights[pid] += value / total
    return weights


class _History:
    def __init__(self):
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
            if played <= 0:
                continue
            minutes[pid] = played
            self.last_team[pid] = tid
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


def build_rotation(rows, path=store.DB_PATH):
    """Return home-minus-away estimates, explicit coverage flags and group names.

    Neutralize all comparisons when one team lacks a usable history. The two
    coverage flags distinguish both covered, neither covered and either side.
    An absent optional database yields no coverage without creating any files.
    """
    values = np.zeros((len(rows), len(COLUMNS)))
    groups = {k: list(cols) for k, cols in GROUPS.items()}
    path = Path(path).resolve()
    if rows.empty or not path.exists():
        return pd.DataFrame(values, columns=COLUMNS, index=rows.index), groups

    dates = pd.to_datetime(rows.Date).dt.date
    days = [d.toordinal() for d in dates]
    identify = lru_cache(None)(team_id)
    home, away = rows.Home.tolist(), rows.Away.tolist()
    history = _History()
    # Stream logs as sorted team games. Each new date consumes the intervening
    # finals, including games without prices, before scoring the target slate.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as con:
        cursor = con.execute(LOGS, (max(dates).isoformat(),))
        results = groupby(cursor, key=lambda row: row[:4])
        upcoming = next(results, None)
        for i in sorted(range(len(rows)), key=days.__getitem__):
            day = days[i]
            while upcoming and date.fromisoformat(upcoming[0][0]).toordinal() < day:
                history.add(*upcoming)
                upcoming = next(results, None)
            h = history.project(identify(home[i]), day)
            a = history.project(identify(away[i]), day)
            values[i, 1] = int(h is not None) - int(a is not None)
            if h is not None and a is not None:
                values[i, 0] = 1.
                values[i, 2:] = h - a
    if not np.isfinite(values).all():
        raise ValueError("Non-finite NBA rotation estimate")
    return pd.DataFrame(values, columns=COLUMNS, index=rows.index), groups
