"""Historical NBA finals and appearance dates, independent of prices and scheduled tips.

The default is a reconstruction from local backfills. Pass an aware observed
timestamp for a receipt-timed calendar. Only completed games on earlier Eastern
dates whose entire box was already received then qualify in that mode.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from itertools import groupby
import json
from operator import attrgetter
from pathlib import Path
import re
import sqlite3

from src.Players.identity import team_id
from src.Players.store import DB_PATH, LOG_COLUMNS, game_fingerprint, timestamp
from . import EASTERN


@dataclass(frozen=True)
class Final:
    game_id: str
    day: str
    home: int
    away: int
    home_points: int
    away_points: int
    season: str
    season_type: str


@dataclass(frozen=True)
class Appearance:
    game_id: str
    day: str
    team: int
    opponent: int
    points: int
    opponent_points: int
    season: str
    season_type: str
    side: str | None


@dataclass(frozen=True)
class Gap:
    day: str
    teams: tuple[int, ...]
    game_id: str
    reason: str


def _day(value):
    if isinstance(value, datetime):
        raise ValueError("Expected an Eastern game date, not a timestamp")
    return (value if isinstance(value, date) else date.fromisoformat(value)).isoformat()


class Calendar:
    """Oriented labels are separate from the history of verified participation."""

    def __init__(self, games=(), neutral=(), gaps=()):
        self.games = tuple(sorted(games, key=attrgetter("day", "game_id")))
        self.neutral = tuple(sorted(neutral, key=attrgetter("day", "game_id", "team")))
        self.gaps = tuple(sorted(gaps, key=attrgetter("day", "game_id")))
        if len({g.game_id for g in self.games}) != len(self.games):
            raise ValueError("Duplicate NBA final ID")
        self._finals = {}
        history = defaultdict(list)
        seasons = defaultdict(list)
        for g in self.games:
            self._finals[g.home, g.away, g.day] = g
            for team, opp, pts, against, side in (
                (g.home, g.away, g.home_points, g.away_points, "HOME"),
                (g.away, g.home, g.away_points, g.home_points, "AWAY"),
            ):
                history[team].append(Appearance(g.game_id, g.day, team, opp, pts, against,
                                                g.season, g.season_type, side))
        for appearance in self.neutral:
            history[appearance.team].append(appearance)
        self._history = {}
        for team, rows in history.items():
            rows.sort(key=attrgetter("day"))
            if len({r.day for r in rows}) != len(rows):
                raise ValueError(f"Multiple NBA appearances on the same day for {team}")
            self._history[team] = tuple(rows)
            for row in rows:
                seasons[team, row.season, row.season_type].append(row)
        self._seasons = {key: tuple(rows) for key, rows in seasons.items()}
        self.last_day = max((rows[-1].day for rows in history.values()), default=None)

    def final(self, home, away, day):
        return self._finals.get((team_id(home), team_id(away), _day(day)))

    def appearances(self, team, season, season_type="Regular Season"):
        return self._seasons.get((team_id(team), season, season_type), ())

    def count(self, team, season, through, season_type="Regular Season"):
        """Inclusive games played, for comparing a dated cumulative snapshot."""
        rows = self.appearances(team, season, season_type)
        return bisect_right(rows, _day(through), key=attrgetter("day"))

    def previous(self, team, day):
        rows = self._history.get(team_id(team), ())
        i = bisect_left(rows, _day(day), key=attrgetter("day"))
        return rows[i - 1] if i else None

    def rest(self, team, day):
        """Calendar days since prior appearance. Check known gaps before use."""
        prior = self.previous(team, day)
        if prior is None:
            return None
        return min(7, (date.fromisoformat(_day(day)) - date.fromisoformat(prior.day)).days)


def _finals(db, cutoff, before):
    # Recheck each normalized box against the marker committed at ingestion.
    # Even internally consistent edits can change the score or the winner.
    fields = [name for name in LOG_COLUMNS if name != "RAW_JSON"]
    query = f"""
        SELECT f.game_id, f.overtimes, f.fingerprint, {", ".join("l." + name for name in fields)}
        FROM player_game_finals f LEFT JOIN player_game_logs l USING(game_id)
        WHERE l.SOURCE='nba' OR l.GAME_ID IS NULL
        ORDER BY f.game_id, l.PLAYER_ID
    """
    for gid, group in groupby(db.execute(query), key=lambda row: row[0]):
        records = list(group)
        _, overtimes, fingerprint = records[0][:3]
        rows = [dict(zip(fields, record[3:], strict=True)) for record in records]
        if rows[0]["GAME_ID"] is None:
            raise ValueError(f"Missing player rows for verified NBA final: {gid}")
        if cutoff and any(r["GAME_DATE"] >= before or timestamp(r["FETCHED_AT"]) > cutoff for r in rows):
            continue
        points, minutes, players = Counter(), Counter(), Counter()
        for row in rows:
            key = (row["GAME_DATE"], row["SEASON"], row["SEASON_TYPE"],
                   row["HOME_AWAY"], row["TEAM_ID"], row["OPPONENT_TEAM_ID"])
            points[key] += row["PTS"]
            minutes[key] += row["MIN"]
            players[key] += not row["DID_NOT_PLAY"]
        # Match ingestion's half-minute rounding tolerance for active players.
        duration = 240 + 25 * overtimes
        if any(r["PTS"] != 2 * r["FGM"] + r["FG3M"] + r["FTM"] for r in rows) or any(
                players[key] < 5 or abs(minutes[key] - duration) > players[key] / 2 for key in points):
            raise ValueError(f"Incomplete minutes or invalid scoring in verified NBA final: {gid}")
        home, away = (next((key for key in points if key[3] == side), None)
                      for side in ("HOME", "AWAY"))
        if (len(points) != 2 or not home or not away or home[:3] != away[:3]
                or home[4:] != away[4:][::-1] or team_id(home[4]) == team_id(away[4])
                or points[home] == points[away]
                or any(not float(score).is_integer() or score <= 0 for score in points.values())):
            raise ValueError(f"Inconsistent verified NBA final: {gid}")
        if game_fingerprint(rows) != fingerprint:
            raise ValueError(f"Player rows differ from verified NBA final fingerprint: {gid}")
        day, season, phase = home[:3]
        yield Final(gid, _day(day), team_id(home[4]), team_id(away[4]),
                    int(points[home]), int(points[away]), season, phase)


def _neutral(gid, scope, day, players, teams):
    """Independently confirm participation when both NBA team rows say '@'.

    Never repair a home designation or write to the verified finals table.
    Check the team pair, player identities, scoring, duration and W/L directly.
    """
    season, phase = scope.split("/")
    year = int(season[:4])
    if (phase != "Regular Season" or season != f"{year}-{(year + 1) % 100:02}"
            or not re.fullmatch(f"nba:002{season[2:4]}[0-9]{{5}}", gid) or len(teams) != 2
            or date.fromisoformat(day).year not in (year, year + 1)):
        return ()
    if any(r["GAME_ID"] != gid[4:] or r["GAME_DATE"] != day
           or str(r["SEASON_ID"]) != "2" + season[:4] for r in teams + players):
        return ()
    ids = {team_id(t["TEAM_ID"]) for t in teams}
    people = {int(p["PLAYER_ID"]) for p in players}
    if (len(ids) != 2 or {team_id(p["TEAM_ID"]) for p in players} != ids
            or len(people) != len(players) or not people or min(people) <= 0):
        return ()
    result = []
    for team, opponent in (teams, teams[::-1]):
        tid, opp = team_id(team["TEAM_ID"]), team_id(opponent["TEAM_ID"])
        left, marker, right = team["MATCHUP"].split()
        points, against, minutes = team["PTS"], opponent["PTS"], team["MIN"]
        squad = [p for p in players if team_id(p["TEAM_ID"]) == tid]
        if ((team_id(left), marker, team_id(right)) != (tid, "@", opp)
                or not isinstance(points, int) or points <= 0 or points == against
                or team["WL"] != ("W" if points > against else "L")
                or minutes != opponent["MIN"] or minutes < 240 or (minutes - 240) % 25
                or len(squad) < 5 or abs(sum(p["MIN"] for p in squad) - minutes) > len(squad) / 2
                or any(p["MATCHUP"] != team["MATCHUP"] or p["WL"] != team["WL"]
                       or not 0 <= p["MIN"] <= minutes / 5
                       or any(not isinstance(p[k], int) or p[k] < 0 for k in ("PTS", "FGM", "FG3M", "FTM"))
                       or p["PTS"] != 2 * p["FGM"] + p["FG3M"] + p["FTM"] for p in squad)
                or any(sum(p[k] for p in squad) != team[k] for k in ("PTS", "FGM", "FG3M", "FTM"))):
            return ()
        result.append(Appearance(gid, day, tid, opp, points, against, season, phase, None))
    return tuple(result)


def _quarantine(db, verified, cutoff, before):
    neutral, gaps = {}, {}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='player_game_quarantine'").fetchone():
        rows = db.execute("""SELECT fetched_at, scope, game_id, error, payload
                             FROM player_game_quarantine ORDER BY fetched_at, game_id""")
        for received, scope, raw, error, payload in rows:
            gid = "nba:" + raw
            if gid in verified or gid in neutral or (cutoff and timestamp(received) > cutoff):
                continue
            players, teams = json.loads(payload)
            # A missing team log may still have player rows. Keep all implicated
            # dates and teams across partial receipts until the game is verified.
            by_day = defaultdict(set)
            for row in teams + players:
                day = _day(row["GAME_DATE"])
                if not cutoff or day < before:
                    participants = by_day[day]
                    try:
                        participants.add(team_id(row["TEAM_ID"]))
                    except ValueError:
                        # The quarantine may itself be for an invalid player
                        # franchise. Still record the known teams' uncertainty.
                        continue
            if not by_day:
                continue
            for day, ids in by_day.items():
                if (gid, day) in gaps:
                    ids.update(gaps[gid, day].teams)
                if not ids:
                    raise ValueError(f"No identifiable team for quarantined game: {gid}")
                gaps[gid, day] = Gap(day, tuple(sorted(ids)), gid, error)
            if error == "Inconsistent home/away sides" and len(by_day) == 1:
                day, = by_day
                try:
                    evidence = _neutral(gid, scope, day, players, teams)
                except (ValueError, KeyError, TypeError):
                    continue
                if evidence:
                    neutral[gid] = evidence
    return [a for pair in neutral.values() for a in pair], [g for g in gaps.values() if g.game_id not in neutral]


def load(path=DB_PATH, *, observed=None):
    """Load a consistent read-only view. Missing archives must never be created."""
    cutoff = before = None
    if observed is not None:
        if not isinstance(observed, datetime) or observed.utcoffset() is None:
            raise ValueError("Observed time must have a timezone")
        cutoff = timestamp(observed)
        before = observed.astimezone(EASTERN).date().isoformat()
    path = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        games = list(_finals(db, cutoff, before))
        neutral, gaps = _quarantine(db, {g.game_id for g in games}, cutoff, before)
    return Calendar(games, neutral, gaps)
