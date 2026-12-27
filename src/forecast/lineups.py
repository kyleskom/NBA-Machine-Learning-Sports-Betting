"""Five-player stints from NBA Stats GameRotation and PlayByPlayV3.

A possession here is a sequence of attempts by the same offense, ending at
a change of offense or period. Attribute it to the players on court at its
first attempt or turnover. This approximates dead-ball changes, technical
fouls and possessions without a shot or turnover. No target-game lineup,
score or participation is available to the predictor.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sqlite3
import zlib

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.Players.store import DB_PATH, timestamp
from .player_impact import _ridge
from .rotation import _shares, prior_games

LINEUP_DIFF = ["lineup_offense", "lineup_defense", "lineup_net", "lineup_continuity", "lineup_bench"]
LINEUP_SUM = [x + "_sum" for x in LINEUP_DIFF]
COLUMNS = ["lineup_covered", *LINEUP_DIFF, *LINEUP_SUM]


def _rotations(gid, rotation, final, roster):
    # Rotation timestamps count tenths of a second from the opening tip.
    shifts = defaultdict(list)
    minutes = Counter()
    for team in rotation["resultSets"]:
        for row in team["rowSet"]:
            entry = dict(zip(team["headers"], row, strict=True))
            player = f"nba:{entry['PERSON_ID']}"
            tid = entry["TEAM_ID"]
            start, end = entry["IN_TIME_REAL"], entry["OUT_TIME_REAL"]
            if (entry["GAME_ID"] != gid or roster.get(player, (None,))[0] != tid
                    or not 0 <= start <= end <= final):
                raise ValueError("Rotation does not match verified game")
            if start == end:
                continue
            shifts[start].append((tid, player, 1))
            shifts[end].append((tid, player, -1))
            minutes[player] += (end - start) / 600
    if any(abs(minutes[p] - m) > 1 for p, (_, m) in roster.items()):
        raise ValueError("Rotation disagrees with verified minutes")
    stops = sorted(shifts)
    if not stops or stops[0] != 0 or stops[-1] != final:
        raise ValueError("Incomplete rotation")
    on = defaultdict(Counter)
    lineups = []
    for tick in stops[:-1]:
        for tid, player, change in shifts[tick]:
            on[tid][player] += change
        if len(on) != 2 or any(sorted(n for n in counts.values() if n) != [1] * 5
                               for counts in on.values()):
            raise ValueError("Ambiguous five-player lineup")
        lineups.append({t: tuple(sorted(+counts)) for t, counts in on.items()})
    return stops, lineups


def _clock(action):
    match = re.fullmatch(r"PT(\d+)M([\d.]+)S", action["clock"])
    if not match or action["period"] < 1:
        raise ValueError("Invalid action clock")
    left = round(10 * (60 * int(match[1]) + float(match[2])))
    period = action["period"]
    if not 0 <= left <= (7200 if period <= 4 else 3000):
        raise ValueError("Clock outside period")
    return min(period, 4) * 7200 + max(0, period - 4) * 3000 - left


class _ScoreConflict(ValueError):
    """The running score may be stale during a replay review."""


def _has_score(event):
    # Older NBA feeds encode a non-scoring event as "0", "0" instead of blanks.
    return event["scoreHome"] != "" and (event["scoreHome"], event["scoreAway"]) != ("0", "0")


def _scoring(actions, roster, points):
    """Reconcile scoring plays against every player's final, ignoring replay score flashes."""
    totals = Counter()
    values = {}
    for i, event in enumerate(actions):
        kind = event["actionType"]
        if kind == "Made Shot":
            value = event["shotValue"]
            if value not in (2, 3):
                raise ValueError("Invalid shot value")
        elif kind == "Free Throw" and _has_score(event) and not event["description"].startswith("MISS "):
            value = 1
        else:
            continue
        player = f"nba:{event['personId']}"
        if roster.get(player, (None,))[0] != event["teamId"]:
            raise ValueError("Unverified scorer")
        totals[player] += value
        values[i] = value
    if totals != Counter(points):
        raise ValueError("Scoring plays disagree with verified player points")
    return values


def possessions(gid, rotation, play, overtime, roster, teams, score, *, points=None):
    """Return (offense, five attackers, five defenders, points) per possession."""
    final = 28800 + 3000 * overtime
    stops, lineups = _rotations(gid, rotation, final, roster)
    game = play["game"]
    actions = game["actions"]
    # A replay notice can follow the final period marker.
    end = len(actions) - 1
    while end >= 0 and actions[end]["actionType"] == "Instant Replay":
        end -= 1
    if (game["gameId"] != gid or end < 0 or actions[end]["actionType"] != "period"
            or actions[end]["subType"] != "end" or _clock(actions[end]) != final
            or (int(actions[end]["scoreHome"]), int(actions[end]["scoreAway"])) != score):
        raise ValueError("Unfinished or mismatched play-by-play")
    values = _scoring(actions, roster, points) if points is not None else None
    previous = (0, 0)
    result = []
    last_key = changed = None
    for i, event in enumerate(actions):
        kind = event["actionType"]
        if kind == "Substitution" or (kind == "period" and event["subType"] == "start"):
            changed = _clock(event)
        updated = previous
        if values is None and _has_score(event):
            updated = (int(event["scoreHome"]), int(event["scoreAway"]))
        if kind not in ("Made Shot", "Missed Shot", "Free Throw", "Turnover", "Heave"):
            if updated != previous:
                raise _ScoreConflict("Unresolved scoring correction")
            continue
        tid = event["teamId"] or event["personId"]  # team turnovers
        if not tid and kind in ("Heave", "Turnover"):
            tid = {"h": teams[0], "v": teams[1]}.get(event["location"])
        if tid not in teams:
            raise ValueError("Action from unknown team")
        side = teams.index(tid)
        if values is not None:
            updated = list(previous)
            updated[side] += values.get(i, 0)
        gained = updated[side] - previous[side]
        if not 0 <= gained <= 3 or updated[1-side] != previous[1-side]:
            raise _ScoreConflict("Inconsistent scoring sequence")
        previous = updated
        key = event["period"], tid
        if key != last_key:
            tick = _clock(event)
            if not 0 <= tick <= final:
                raise ValueError("Action outside game")
            # A scoring play at a substitution timestamp belongs to the
            # preceding unit until the feed records the substitution.
            search = bisect_right if changed == tick else bisect_left
            unit = lineups[max(0, search(stops[:-1], tick) - 1)]
            result.append([tid, unit[tid], unit[teams[1-side]], 0])
            last_key = key
        result[-1][3] += gained
    if tuple(previous) != score or {r[0] for r in result} != set(teams):
        raise ValueError("Play-by-play disagrees with verified score")
    return result


def verified_games(db, through, observed=None, errors=None, start=date.min):
    """Match each source pair to an unchanged final. Ignore rejected games."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nba_lineup_sources'").fetchone():
        return
    query = """SELECT l.GAME_DATE, f.game_id, f.overtimes
               FROM nba_lineup_sources s JOIN player_game_finals f USING(game_id, fingerprint)
               JOIN player_game_logs l USING(game_id)
               WHERE l.GAME_DATE >= ? AND l.GAME_DATE < ? AND l.SOURCE='nba'
               GROUP BY l.GAME_DATE, f.game_id, f.overtimes"""
    args = [start.isoformat(), through.isoformat()]
    if observed is not None:
        query += " HAVING MAX(s.fetched_at) <= ? AND MAX(l.FETCHED_AT) <= ?"
        args.extend([timestamp(observed)] * 2)
    # Release the archive-wide read lock before decoding many seasons of
    # source JSON, so a concurrent download can keep committing each game.
    games = db.execute(query + " ORDER BY l.GAME_DATE, f.game_id", args).fetchall()
    for day, gid, ot in games:
        roster, teams, score, points = {}, {}, Counter(), {}
        records = db.execute("""SELECT PLAYER_ID, TEAM_ID, HOME_AWAY, MIN, PTS
                                FROM player_game_logs WHERE GAME_ID=? AND SOURCE='nba'""", (gid,))
        for pid, team, side, minutes, pts in records:
            roster[pid] = team, minutes
            points[pid] = pts
            teams[side] = team
            score[side] += pts
        try:
            raw = db.execute("SELECT rotation, actions FROM nba_lineup_sources WHERE game_id=?", (gid,)).fetchone()
            rotation, play = (json.loads(zlib.decompress(x)) for x in raw)
            sides = teams["HOME"], teams["AWAY"]
            args = (gid.removeprefix("nba:"), rotation, play, ot, roster,
                    sides, (score["HOME"], score["AWAY"]))
            try:
                data = possessions(*args)
            except _ScoreConflict:
                data = possessions(*args, points=points)
        except (ValueError, KeyError, TypeError, OverflowError, zlib.error) as exc:
            if errors is not None:
                errors[gid] = str(exc)
            continue
        yield gid, day, sides, data


def archive(db, through, observed=None, errors=None, start=date.min):
    for _, day, sides, data in verified_games(db, through, observed, errors, start):
        yield date.fromisoformat(day).toordinal(), sides, data


def matchups(data):
    """Combine possessions played by the same attacking and defending units."""
    counts = Counter()
    scores = Counter()
    for tid, attack, defense, pts in data:
        counts[tid, attack, defense] += 1
        scores[tid, attack, defense] += pts
    for key, count in counts.items():
        yield *key, count, scores[key]


def _weekly(games, mondays):
    # Repeated unit matchups share a sparse row. Signed offense and defense
    # columns fit points scored and prevented per 100 estimated possessions.
    ids = {}
    columns, weights, points, days = [], [], [], []
    for played, _, data in games:
        for _, attack, defense, count, score in matchups(data):
            for j, unit in enumerate((attack, defense)):
                columns.extend(2 * ids.setdefault(pid, len(ids)) + j for pid in unit)
            weights.append(count / 100)
            points.append(100 * score / count)
            days.append(played)
    matrix = csr_matrix((np.tile([1.] * 5 + [-1.] * 5, len(weights)), columns,
                         np.arange(0, len(columns) + 1, 10)), shape=(len(weights), 2 * len(ids)))
    days, weights, points = map(np.array, (days, weights, points))
    players = np.array(list(ids))
    ratings = {}
    for day in sorted(mondays):
        # Keep only players present in this training window. Otherwise a
        # player last seen three years ago would count as covered.
        lo, hi = np.searchsorted(days, [day - 730, day])
        if lo == hi:
            ratings[day] = {}
            continue
        sample = matrix[lo:hi]
        active, first = np.unique(sample.indices // 2, return_index=True)
        active = active[first.argsort()]
        selected = (active[:, None] * 2 + [0, 1]).ravel()
        decay = np.exp2((days[lo:hi] - day) / 270)
        beta = _ridge(sample[:, selected], weights[lo:hi] * decay, points[lo:hi])
        ratings[day] = dict(zip(players[active], beta.reshape(-1, 2)))
    return ratings


def _project(team, day, rotations, last, units, ratings):
    history = rotations[team]
    if len(history) < 3 or day - history[0][0] > 21 or not ratings:
        return None
    mix = _shares(history)
    players = sorted((p for p in mix if last[p] == team), key=lambda p: (-mix[p], p))
    if len(players) < 5:
        return None
    w = np.array([mix[p] for p in players])
    w /= w.sum()
    beta = np.array([ratings.get(p, (0., 0.)) for p in players])
    offense, defense = 5 * w @ beta
    bench = w[5:] @ beta[5:].sum(axis=1) / w[5:].sum() if len(w) > 5 else 0.
    # Weight prior five-man units by the share of their projected rotation
    # still on this roster. Shrink net scoring toward zero with 200 possessions.
    margin = support = volume = 0.
    projected = dict(zip(players, w))
    for played, groups in reversed(units[team]):
        if day - played > 90:
            break
        for unit, (count, net) in groups.items():
            overlap = sum(projected.get(p, 0.) for p in unit)
            margin += overlap * net
            support += overlap * count / 2
            volume += count / 2
    if not support or not any(player in ratings for player in players):
        return None
    return np.array([offense, defense, 100 * margin / (200 + support), support / volume, bench])


def build_lineups(rows, path=DB_PATH, *, observed=None, rounded_transfers=True):
    """Estimate pregame two-way impact and lineup continuity using earlier dates only."""
    out = pd.DataFrame(0., columns=COLUMNS, index=rows.index)
    if rows.empty or path is None or not Path(path).is_file():
        return out
    dates = pd.to_datetime(rows.Date).dt.date
    mondays = {d.toordinal() - d.weekday() for d in dates}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        games = deque(archive(db, dates.max(), observed, start=dates.min() - timedelta(days=736)))
    if not games:
        return out
    rotations = defaultdict(lambda: deque(maxlen=3))
    last = {}

    def update(key, records):
        date_key, _, team, season = key
        minutes = {}
        for row in records:
            pid, played = row[4:6]
            if played > 0 or rounded_transfers:
                last[pid] = team
            if played > 0:
                minutes[pid] = played
        if minutes:
            rotations[team].append((date.fromisoformat(date_key).toordinal(), season, minutes))

    weekly = _weekly(games, mondays)
    units = defaultdict(deque)
    for i, day, home, away in prior_games(rows, path, "AST", update, observed):
        while games and games[0][0] < day:
            played, sides, data = games.popleft()
            if day - played > 90:
                continue
            groups = {team: defaultdict(lambda: [0, 0]) for team in sides}
            for team, attack, defense, pts in data:
                opponent = sides[1] if team == sides[0] else sides[0]
                for tid, unit, score in ((team, attack, pts), (opponent, defense, -pts)):
                    groups[tid][unit][0] += 1
                    groups[tid][unit][1] += score
            for team in sides:
                while units[team] and units[team][0][0] < day - 90:
                    units[team].popleft()
                units[team].append((played, groups[team]))
        monday = day - date.fromordinal(day).weekday()
        h, a = (_project(team, day, rotations, last, units, weekly[monday]) for team in (home, away))
        if h is not None and a is not None:
            out.iloc[i] = np.r_[1., h - a, h + a]
    return out
