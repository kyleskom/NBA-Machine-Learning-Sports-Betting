"""Retrospective player form and redistribution of offensive opportunities.

Use prior NBA finals only. Recovered history can postdate a decision, so
these features do not establish that the feed was available in live trading.
"""
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import date
from itertools import groupby
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.Players.store import DB_PATH

SIDE = {
    "Player form": ["form_scoring", "form_playmaking", "form_perimeter"],
    "Player roles": ["form_redistribution", "form_concentration"],
}
GROUPS = {**SIDE, **{k + " totals": [c + "_sum" for c in v] for k, v in SIDE.items()}}
SQL = """
    SELECT GAME_DATE, GAME_ID, TEAM_ID, SEASON, PLAYER_ID, MIN,
           PTS, FGA, FTA, FG3A, AST, TOV
    FROM player_game_logs JOIN player_game_finals USING(game_id)
    WHERE SOURCE='nba' AND GAME_DATE < ?
    ORDER BY GAME_DATE, GAME_ID, TEAM_ID, PLAYER_ID
"""


class _Player:
    """Keep six recent appearances disjoint from the longer career sample."""
    def __init__(self):
        self.games = deque()
        self.recent = np.zeros(7)
        self.career = np.zeros(7)

    def update(self, day, minutes, points, fga, fta, threes, assists, turnovers):
        shots = fga + .44 * fta
        line = np.array([minutes, points, shots, fga, threes, assists - turnovers, shots + turnovers])
        self.recent += line
        self.games.append((day, line))
        while len(self.games) > 6 or day - self.games[0][0] > 30:
            _, old = self.games.popleft()
            self.recent -= old
            self.career += old
        return line[-1]

    def estimates(self):
        # Fixed shrinkage priors. No full-season averages or future player
        # identities enter the baseline. Usage is a proxy for possessions ended.
        minutes, points, shots, fga, threes, net_ast, used = self.career
        scoring = (points + 110) / (shots + 100)
        passing = (net_ast + 10) / (minutes + 240)
        perimeter = (threes + 35) / (fga + 100)
        value = (points + 100) / (used + 100)
        minutes, points, shots, fga, threes, net_ast, _ = self.recent
        return ((points - scoring * shots) / (shots + 60),
                36 * (net_ast - passing * minutes) / (minutes + 120),
                (threes - perimeter * fga) / (fga + 60), value)


def _shares(games):
    volumes = Counter()
    for _, _, opportunities in games:
        volumes.update(opportunities)
    total = sum(volumes.values())
    return {pid: amount / total for pid, amount in volumes.items() if amount > 0}


def _project(team, day, teams, players, affiliations):
    history = teams[team]
    if not history or day - history[-1][0] > 14:
        return None
    games = [g for g in history if g[1] == history[-1][1] and day - g[0] <= 60]
    if len(games) < 10:
        return None
    # Last five team games versus the preceding five to ten team games.
    # A transfer already observed elsewhere retires the player's current share.
    new = _shares(games[-5:])
    old = _shares(games[:-5])
    new = {pid: w for pid, w in new.items() if affiliations[pid] == team}
    if not new or not old:
        return None
    total = sum(new.values())
    scoring = passing = perimeter = redistribution = concentration = 0.
    for pid in sorted(old.keys() | new.keys()):
        current = new.get(pid, 0.) / total
        prior = old.get(pid, 0.)
        skill, creation, mix, value = players[pid].estimates()
        scoring += current * skill
        passing += current * creation
        perimeter += current * mix
        # Hold career scoring per used opportunity fixed. This separates
        # changes in who ends possessions from changes in conversion rates.
        redistribution += (current - prior) * value
        concentration += current ** 2 - prior ** 2
    return np.array([scoring, passing, perimeter, redistribution, concentration])


def build_form(rows, path=DB_PATH):
    """Home less away for moneylines, combined exposures for totals.

    Unsupported comparisons are neutral zeros. The recent form measures are
    shrunk residuals against earlier appearances, not trailing averages alone.
    """
    groups = {label: list(columns) for label, columns in GROUPS.items()}
    columns = [c for values in groups.values() for c in values]
    out = np.zeros((len(rows), len(columns)))
    if rows.empty or path is None or not Path(path).is_file():
        return pd.DataFrame(out, index=rows.index, columns=columns), groups

    dates = pd.to_datetime(rows.Date).dt.date
    teams = defaultdict(lambda: deque(maxlen=15))
    players = defaultdict(_Player)
    affiliations = {}
    games = list(zip(dates, rows.Home, rows.Away, strict=True))
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        records = db.execute(SQL, (max(dates).isoformat(),))
        logs = groupby(records, key=lambda record: record[:4])
        upcoming = next(logs, None)
        for i, (day, home, away) in sorted(enumerate(games), key=lambda item: item[1][0]):
            while upcoming and date.fromisoformat(upcoming[0][0]) < day:
                (played, _, team, season), squad = upcoming
                when = date.fromisoformat(played).toordinal()
                usage = {}
                for record in squad:
                    pid = record[4]
                    # A roster observation can establish a team change even
                    # when the source rounds a brief stint to zero minutes.
                    affiliations[pid] = team
                    # Keep recorded offensive events without inventing minutes.
                    # An empty line alone cannot establish an appearance.
                    if not any(record[5:]):
                        continue
                    usage[pid] = players[pid].update(when, *record[5:])
                teams[team].append((when, season, usage))
                upcoming = next(logs, None)
            h, a = (_project(team_id(t), day.toordinal(), teams, players, affiliations) for t in (home, away))
            if h is not None and a is not None:
                out[i] = np.concatenate([h - a, h + a])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite player form estimate")
    return pd.DataFrame(out, index=rows.index, columns=columns), groups
