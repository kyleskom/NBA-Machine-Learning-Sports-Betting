"""Online, opponent-adjusted point and pace projections from earlier NBA boxes.

Historical research may recover finals later. Live runs also require receipt.
Player sums miss team turnovers. Both teams share one estimated possession
count per game, and pace and point projections use regulation-length minutes.
"""
from collections import defaultdict
from contextlib import closing
from datetime import date
from itertools import groupby
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.special import ndtri

from src.Players.identity import team_id
from src.Players.store import DB_PATH, timestamp

GROUPS = {
    "Possession ratings": [
        "poss_attack", "poss_defense", "poss_tempo",
        "poss_attack_sum", "poss_defense_sum", "poss_tempo_sum",
    ],
    "Possession changes": [
        "poss_attack_shift", "poss_defense_shift", "poss_tempo_shift",
        "poss_attack_shift_sum", "poss_defense_shift_sum", "poss_tempo_shift_sum",
    ],
    "Possession vs market": [
        "poss_margin_gap", "poss_fast_margin_gap", "poss_total_gap_sum", "poss_fast_total_gap_sum",
    ],
}


def _games(con, through, observed=None):
    """Read both sides of each verified game, including games without odds."""
    params = [through.isoformat()]
    query = """
        SELECT l.GAME_DATE, l.GAME_ID, l.TEAM_ID, l.OPPONENT_TEAM_ID, l.HOME_AWAY,
               f.overtimes, SUM(l.PTS), SUM(l.FGA + .44*l.FTA - l.OREB + l.TOV)
        FROM player_game_logs l JOIN player_game_finals f ON f.game_id=l.GAME_ID
        WHERE l.SOURCE='nba' AND l.GAME_DATE < ?
    """
    if observed is not None:
        query += " AND l.FETCHED_AT <= ?"
        params.append(timestamp(observed))
    cursor = con.execute(query + " GROUP BY l.GAME_ID, l.TEAM_ID ORDER BY l.GAME_DATE, l.GAME_ID", params)
    for (day, gid), group in groupby(cursor, lambda r: r[:2]):
        sides = list(group)
        if len(sides) != 2 or {s[4] for s in sides} != {"HOME", "AWAY"}:
            raise ValueError(f"Incomplete possession inputs for {gid}")
        h, a = sides if sides[0][4] == "HOME" else sides[::-1]
        if h[2:4] != (a[3], a[2]) or min(h[7], a[7]) <= 0 or h[5] < 0:
            raise ValueError(f"Invalid possession inputs for {gid}")
        possessions = (h[7] + a[7]) / 2
        pace = possessions * 48 / (48 + 5 * h[5])
        yield date.fromisoformat(day), h[2], a[2], 100*h[6]/possessions, 100*a[6]/possessions, pace


class _Ratings:
    """Separate slow and fast updates against the same pregame opponents.

    Attack is points above the league average per 100 possessions. Defense
    measures points prevented. Each pace effect is an additive contribution
    to the game's combined tempo estimate. Gains are fixed research priors.
    """

    def __init__(self):
        self.points = 108.
        self.pace = 98.
        self.advantage = 2.5
        self.teams = defaultdict(lambda: np.zeros((2, 3)))
        self.seen = {}
        self.gain = np.array([.04, .12])

    def _state(self, team, day):
        # Shrink long layoffs, with stronger carryover for the slower rating.
        # Accessing a forecast must never mutate the historical state.
        rating = self.teams[team]
        if team in self.seen and (day - self.seen[team]).days > 50:
            return rating * np.array([[.5], [.2]])
        return rating

    def _expect(self, home, away):
        host = self.points + .5 * self.advantage + home[:, 0] - away[:, 1]
        visitor = self.points - .5 * self.advantage + away[:, 0] - home[:, 1]
        pace = self.pace + home[:, 2] + away[:, 2]
        return host, visitor, pace

    def add(self, day, home, away, host, visitor, pace):
        h, a = self._state(home, day), self._state(away, day)
        ph, pa, pp = self._expect(h, a)
        # Credit an attack for exceeding what its opponent usually allows.
        # The other side's defense receives the opposite update.
        dh = np.clip(host - ph, -25, 25) * self.gain
        da = np.clip(visitor - pa, -25, 25) * self.gain
        dp = np.clip(pace - pp, -12, 12) * self.gain
        self.teams[home] = .99 * h + np.column_stack((dh, -da, dp))
        self.teams[away] = .99 * a + np.column_stack((da, -dh, dp))
        self.seen[home] = self.seen[away] = day
        # Slow league-level drift accounts for changing rules and scoring eras.
        self.points += .008 * ((host + visitor) / 2 - self.points)
        self.pace += .008 * (pace - self.pace)
        self.advantage += .002 * (host - visitor - self.advantage)

    def matchup(self, day, home, away):
        h, a = self._state(home, day), self._state(away, day)
        host, visitor, pace = self._expect(h, a)
        return host, visitor, pace, h, a

    def project(self, day, home, away, margin, total):
        host, visitor, pace, h, a = self.matchup(day, home, away)
        diff, combined = h - a, h + a
        predicted_margin = (host - visitor) * pace / 100
        predicted_total = (host + visitor) * pace / 100
        return [*diff[0], *combined[0], *(diff[1] - diff[0]), *(combined[1] - combined[0]),
                *(predicted_margin - margin), *(predicted_total - total)]


def build_possessions(rows, path=DB_PATH, *, matchup=False, observed=None):
    """Return aligned feature groups. Suffix _sum denotes a totals-only input.

    The no-vig probit margin proxy uses the same 12-point scale as study.py.
    The current market enters only the gap features, never the team updates.
    If either team has no earlier box, its matchup is left at neutral zeros.
    """
    groups = {k: list(v) for k, v in GROUPS.items()}
    columns = [c for group in groups.values() for c in group]
    if matchup:
        columns = ["home_efficiency", "away_efficiency", "tempo"]
        groups = {"Matchup": columns}
    values = np.zeros((len(rows), len(columns)))
    if rows.empty or path is None or not Path(path).is_file():
        return pd.DataFrame(values, index=rows.index, columns=columns), groups
    slates = defaultdict(list)
    margins = None if matchup else 12 * ndtri(rows.fair.to_numpy(dtype=float))
    for i, (day, h, a) in enumerate(zip(rows.Date, rows.Home, rows.Away, strict=True)):
        slates[date.fromisoformat(day)].append((i, team_id(h), team_id(a)))
    ratings = _Ratings()
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        history = _games(con, max(slates), observed)
        game = next(history, None)
        for day in sorted(slates):
            while game is not None and game[0] < day:
                ratings.add(*game)
                game = next(history, None)
            for i, home, away in slates[day]:
                if home in ratings.seen and away in ratings.seen:
                    if matchup:
                        values[i] = [v[0] for v in ratings.matchup(day, home, away)[:3]]
                    else:
                        values[i] = ratings.project(day, home, away, margins[i], float(rows.OU.iloc[i]))
    if not np.isfinite(values).all():
        raise ValueError("Invalid possession features")
    return pd.DataFrame(values, index=rows.index, columns=columns), groups
