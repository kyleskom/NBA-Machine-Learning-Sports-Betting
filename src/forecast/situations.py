"""Retrospective schedule, travel and matchup features for the moneyline study.

Only prior dates can update team state. Validated NBA box scores also cover
games missing from the historical odds archive. These are reconstructed finals
whose ingestion can postdate the forecast, unsuitable for live as-of replay.
"""
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import date, datetime
from functools import lru_cache
from itertools import groupby
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.Players.store import DB_PATH


GROUPS = {
    "Schedule density": ["games_3d", "games_6d", "road_games_6d", "ot_periods_3d"],
    "Travel": ["short_trip_km", "east_shift", "west_shift", "altitude_arrival"],
    "Adjusted margin": ["adjusted_strength", "strength_change"],
    "Matchup": ["match_shooting", "match_turnovers", "match_rebounds", "match_foul_rate"],
}

# Rounded metro positions approximate the route between consecutive games.
# No observed flight paths, departure times or claims of actual jet lag.
_CITIES = {
    "New_York": {
        "ATL": (33.7, -84.4), "BOS": (42.4, -71.1), "BKN": (40.7, -74),
        "CHA": (35.2, -80.8), "CLE": (41.5, -81.7), "DET": (42.3, -83),
        "IND": (39.8, -86.2), "MIA": (25.8, -80.2), "NYK": (40.7, -74),
        "ORL": (28.5, -81.4), "PHI": (40, -75.2), "TOR": (43.6, -79.4),
        "WAS": (38.9, -77),
    },
    "Chicago": {
        "CHI": (41.9, -87.7), "DAL": (32.8, -96.8), "HOU": (29.8, -95.4),
        "MEM": (35.1, -90), "MIL": (43, -87.9), "MIN": (45, -93.3),
        "NOP": (30, -90.1), "OKC": (35.5, -97.5), "SAS": (29.4, -98.5),
    },
    "Denver": {"DEN": (39.7, -105), "UTA": (40.8, -111.9)},
    "Phoenix": {"PHX": (33.4, -112.1)},
    "Los_Angeles": {
        "GSW": (37.8, -122.4), "LAL": (34, -118.3), "LAC": (34, -118.3),
        "POR": (45.5, -122.7), "SAC": (38.6, -121.5),
    },
}
LOCATIONS = {team_id(team): (*coords, zone) for zone, cities in _CITIES.items()
             for team, coords in cities.items()}


def _venue(home, day):
    # The 2020 bubble had one site. Toronto played in Tampa in 2020–21.
    # Other neutral or international fixtures remain home-city proxies.
    if date(2020, 7, 30) <= day <= date(2020, 10, 11):
        return LOCATIONS[team_id("ORL")]
    if home == team_id("TOR") and date(2020, 12, 22) <= day <= date(2021, 5, 16):
        return (28, -82.5, "New_York")
    return LOCATIONS[home]


@lru_cache(maxsize=2048)
def _km(origin, target):
    a, b, c, d = map(radians, (*origin[:2], *target[:2]))
    h = sin((a - c) / 2) ** 2 + cos(a) * cos(c) * sin((b - d) / 2) ** 2
    return 12742 * asin(sqrt(h))


def _offset(city, day):
    # Use the game date in both zones to isolate travel from clock changes.
    zone = ZoneInfo("America/" + city[2])
    return datetime(day.year, day.month, day.day, 12, tzinfo=zone).utcoffset().total_seconds() / 3600


def _load(history, venue, day):
    week = [(day - d, road, ot) for d, _, road, ot in history if (day - d).days <= 6]
    count = sum(delta.days <= 3 for delta, _, _ in week)
    road = sum(away for _, away, _ in week)
    overtime = sum(ot for delta, _, ot in week if delta.days <= 3)
    if not count:
        return np.array([0, len(week), road, 0, 0, 0, 0, 0])
    last, origin, _, _ = history[-1]
    rest = (day - last).days
    shift = _offset(venue, day) - _offset(origin, day)
    altitude = venue[2] == "Denver" and origin[2] != "Denver"
    return np.array([count, len(week), road, overtime, _km(origin, venue) / rest,
                     max(shift, 0) / rest, max(-shift, 0) / rest, altitude / rest])


def _rates(team, opponent):
    """Opportunity-based estimates. Turnovers include player turnovers only."""
    _, made, attempts, threes, free, turnovers, off, _ = team
    possessions = attempts + .44 * free - off + turnovers
    if min(attempts, possessions, off + opponent[-1]) <= 0:
        raise ValueError("Invalid NBA opportunity counts")
    return np.array([(made + .5 * threes) / attempts, turnovers / possessions,
                     off / (off + opponent[-1]), free / attempts])


def _boxes(path, through):
    games = defaultdict(dict)
    if path is None or not Path(path).exists():
        return games
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        cursor = con.execute("""
            SELECT GAME_ID, GAME_DATE, TEAM_ID, OPPONENT_TEAM_ID, HOME_AWAY, OVERTIMES,
                   SUM(PTS), SUM(FGM), SUM(FGA), SUM(FG3M), SUM(FTA), SUM(TOV), SUM(OREB), SUM(DREB)
            FROM player_game_logs JOIN player_game_finals USING(game_id)
            WHERE SOURCE='nba' AND GAME_DATE < ?
            GROUP BY game_id, TEAM_ID ORDER BY game_id
        """, (through.isoformat(),))
        for gid, sides in groupby(cursor, key=lambda r: r[0]):
            teams = {r[4]: r for r in sides}
            if set(teams) != {"HOME", "AWAY"}:
                raise ValueError(f"Missing NBA game side for {gid}")
            home, away = teams["HOME"], teams["AWAY"]
            day, h, a, _, ot = home[1:6]
            if away[1:4] != (day, a, h):
                raise ValueError(f"Inconsistent NBA matchup for {gid}")
            host, visitor = home[6:], away[6:]
            # Dampen the impact of longer games on the separate margin model.
            margin = (host[0] - visitor[0]) * 48 / (48 + 5 * ot)
            games[date.fromisoformat(day)][h, a] = (
                margin, ot, _rates(host, visitor), _rates(visitor, host))
    return games


def build_situations(rows, path=DB_PATH):
    """Return home less away exposures aligned to any input order, including duplicate indices.

    The fast and slow point ratings update on clipped residuals against the
    opponent's pregame rating. Matchups multiply one team's shrunk attack rates
    by the opponent's allowed rates relative to fixed neutral priors. Defaults
    are research assumptions. Keep them fixed during held-out evaluation.
    """
    groups = {key: list(cols) for key, cols in GROUPS.items()}
    columns = [name for group in groups.values() for name in group]
    values = np.zeros((len(rows), len(columns)))
    slates = defaultdict(list)
    for i, r in enumerate(rows.itertuples(index=False)):
        slates[date.fromisoformat(r.Date)].append((i, team_id(r.Home), team_id(r.Away), r.Win_Margin))
    if not slates:
        return pd.DataFrame(values, index=rows.index, columns=columns), groups
    boxes = _boxes(path, max(slates))
    trips = defaultdict(lambda: deque(maxlen=6))
    rating = defaultdict(lambda: np.zeros(2))
    neutral = np.array([.53, .13, .24, .25])
    attack = defaultdict(lambda: neutral.copy())
    allowed = defaultdict(lambda: neutral.copy())
    last = None
    for day in sorted(boxes.keys() | slates.keys()):
        if last and (day - last).days > 50:
            attack.clear()
            allowed.clear()
            for key in rating:
                rating[key] *= .5
        last = day
        games = boxes.get(day, {}).copy()
        observed = {t for pair in games for t in pair}
        slate = slates.get(day, [])
        appearances = Counter(t for _, h, a, _ in slate for t in (h, a))
        for i, h, a, margin in slate:
            site = _venue(h, day)
            slow, fast = rating[h] - rating[a]
            matchup = (attack[h] * allowed[a] - attack[a] * allowed[h]) / neutral
            values[i] = [*(_load(trips[h], site, day) - _load(trips[a], site, day)),
                         slow, fast - slow, *matchup]
            # Prefer the validated NBA stream. Skip ambiguous archive dates.
            if h not in observed and a not in observed and appearances[h] == appearances[a] == 1:
                games[h, a] = (margin, 0, None, None)
        for (h, a), (margin, ot, home_rates, away_rates) in games.items():
            site = _venue(h, day)
            residual = np.clip(margin - 2.5 - rating[h] + rating[a], -25, 25)
            change = residual * np.array([.04, .12])
            rating[h] += change
            rating[a] -= change
            for team, opponent, rates in ((h, a, home_rates), (a, h, away_rates)):
                trips[team].append((day, site, team == a, ot))
                if rates is not None:
                    attack[team] += .08 * (rates - attack[team])
                    allowed[opponent] += .08 * (rates - allowed[opponent])
    if not np.isfinite(values).all():
        raise ValueError("Undefined schedule or matchup feature")
    return pd.DataFrame(values, index=rows.index, columns=columns), groups
