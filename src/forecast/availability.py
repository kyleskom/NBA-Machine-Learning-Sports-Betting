"""Project historical and live rotations. Publication time does not imply live receipt."""
from collections import defaultdict, deque
from contextlib import closing
from datetime import date, datetime, time, timedelta
from itertools import groupby
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.Players.identity import name_key, team_id
from src.Players.nba_reports import EASTERN
from src.Players.store import timestamp

# Fixed sensitivity assumptions for projected playing time, not diagnosed probabilities.
WEIGHTS = {"OUT": 0., "DOUBTFUL": .25, "QUESTIONABLE": .5, "PROBABLE": .9, "ACTIVE": 1.}
GROUPS = {"Reported absences": ["report_out", "report_uncertain", "report_largest"],
          "Replacement roles": ["report_creation", "report_depth", "report_perimeter"]}
COLUMNS = [name for values in GROUPS.values() for name in values]
SQL = """
    SELECT GAME_DATE, TEAM_ID, SEASON, PLAYER_ID, PLAYER_NAME, MIN, PTS, AST, FG3A
      FROM player_game_logs JOIN player_game_finals USING (game_id)
      WHERE SOURCE='nba' AND GAME_DATE BETWEEN ? AND ? AND coalesce(DID_NOT_PLAY,0)=0
"""
ORDER = " ORDER BY GAME_DATE, TEAM_ID, PLAYER_ID"


def cutoff(day, report_hour=16):
    return datetime.combine(date.fromisoformat(day), time(report_hour, 45), EASTERN)


def reports_as_published(con, observed=None, received_by=None, report_hour=16):
    snapshots = {}
    condition, params = "", ()
    if observed is not None:
        condition = " AND game_date=? AND fetched_at<=?"
        params = (observed.astimezone(EASTERN).date().isoformat(), timestamp(observed))
    elif received_by is not None:
        condition, params = " AND fetched_at<=?", (timestamp(received_by),)
    for day, published, effective, received, teams, records, digest in con.execute("""
        SELECT game_date, published_at, effective_at, fetched_at, complete_teams, records, content_sha256
        FROM player_report_snapshots
        WHERE kind='injuries' AND source='nba_official_pdf' AND published_at IS NOT NULL
    """ + condition + " ORDER BY published_at, fetched_at, snapshot_id", params):
        decision = observed or cutoff(day, report_hour)
        age = timedelta(minutes=15 if observed is None else 60)
        if not timestamp(decision - age) <= published <= timestamp(decision):
            continue
        if effective > timestamp(decision) or received < published:
            continue
        listed = {tid: [] for tid in json.loads(teams)}
        for report in json.loads(records):
            if report["team_id"] in listed:
                listed[report["team_id"]].append(report)
        snapshots[day] = (listed, published, received, digest)
    return snapshots


def scheduled_tips(schedule):
    tips = defaultdict(set)
    for game in schedule.itertuples():
        if "To be announced" in (game.Home, game.Away):
            continue
        when = datetime.fromisoformat(timestamp(game.tip)).astimezone(EASTERN)
        if when.date().isoformat() != game.Date:
            raise ValueError("Scheduled Eastern date mismatch")
        tips[game.Date, team_id(game.Home), team_id(game.Away)].add(when)
    return {k: next(iter(v)) for k, v in tips.items() if len(v) == 1}


def allocate(weights, caps):
    """Project 240 minutes by proportional redistribution with individual caps."""
    remaining = np.asarray(weights, dtype=float).copy()
    caps = np.asarray(caps, dtype=float)
    if (remaining < 0).any() or (caps < 0).any():
        raise ValueError("Negative rotation allocation")
    minutes = np.zeros(len(remaining))
    for _ in range(len(minutes) + 1):
        if remaining.sum() <= 0:
            break
        increment = (240 - minutes.sum()) * remaining / remaining.sum()
        minutes += np.minimum(increment, caps - minutes)
        if abs(minutes.sum() - 240) < 1e-7:
            return minutes
        remaining[minutes >= caps - 1e-8] = 0.
    return None


def project(history, affiliations, team, day, reports, *, evaluate=True):
    """Project minutes twice using the same players and earlier team appearances."""
    if not history or not reports or day - history[-1][0] > 14:
        return None
    recent = [(played, squad) for played, season, squad in history
              if season == history[-1][1] and day - played <= 45]
    games = [squad for _, squad in recent]
    if len(games) < 5:
        return None
    names, stats = defaultdict(set), defaultdict(lambda: np.zeros(4))
    shares = defaultdict(float)
    for i, game in enumerate(games):
        total = sum(row[1] for row in game.values())
        for pid, (name, minutes, points, assists, threes) in game.items():
            if affiliations[pid] != team:
                continue
            names[name_key(name)].add(pid)
            stats[pid] += (minutes, points, assists, threes)
            # Recent minutes receive more weight while reserving a path for depth players.
            shares[pid] += minutes / total * (.3 / len(games) + (.7 / 3 if i >= len(games) - 3 else 0))
    ids = sorted(p for p in shares if shares[p] > 0)
    base = allocate([shares[p] for p in ids], np.full(len(ids), 48.))
    if base is None:
        return None
    status, caps, reasons = {}, {}, {}
    for record in reports:
        if record["status"] not in WEIGHTS or record["team_id"] != team:
            return None
        candidates = names.get(name_key(record["player_name"]), set())
        pid = record["player_id"]
        if not pid:
            if len(candidates) > 1:
                return None
            pid = next(iter(candidates), None)
        if pid not in ids:
            continue
        if pid in status:
            return None
        status[pid] = record["status"]
        caps[pid] = record.get("minutes_limit")
        reasons[pid] = record.get("reason") or ""
    matched = len(status)
    fractions = np.array([WEIGHTS[status.get(p, "ACTIVE")] for p in ids])
    limits = np.array([48 if caps.get(p) is None else caps[p] for p in ids])
    caps = np.minimum(limits, np.where(fractions < 1, base * fractions, 48.))
    revised = allocate(base * fractions, caps)
    if revised is None:
        return None
    minutes, points, assists, threes = np.array([stats[p] for p in ids]).T
    creation = (points + 2 * assists + 120 * .7) / (minutes + 120)
    perimeter = (threes + 120 * .15) / (minutes + 120)
    delta = revised - base
    lost = (base - caps).clip(min=0)
    values = [lost[fractions == 0].sum(), lost[fractions > 0].sum(), lost.max(),
              delta @ creation, delta[base < 20].sum(), delta @ perimeter]
    if not evaluate:
        return np.array(values), None, None, matched, []
    known = []
    days = np.array([day - played for played, _ in recent])
    for i, pid in enumerate(ids):
        prior = np.array([squad[pid][1] if pid in squad else 0. for squad in games])
        known.append(dict(team=team, pid=pid, baseline=base[i], adjusted=revised[i],
                          last=prior[-1], recent=prior[-3:].mean(), average=prior.mean(),
                          variability=prior.std(), appearances=np.count_nonzero(prior),
                          days_since_played=days[prior > 0].min(), team_gap=days[-1],
                          week_minutes=prior[days <= 7].sum(), history_games=len(games),
                          listed=pid in status, reason=reasons.get(pid, ""), minute_cap=limits[i],
                          status_weight=fractions[i], out_minutes=values[0],
                          creation=creation[i], perimeter=perimeter[i]))
    return np.array(values), dict(zip(ids, base)), dict(zip(ids, revised)), matched, known


def normalize_actual(squad):
    total = sum(row[1] for row in squad.values())
    return {pid: row[1] * 240 / total for pid, row in squad.items()}


def minute_errors(actual, before, after):
    """Only evaluation can see the actual rotation, including unexpected entrants."""
    ids = actual.keys() | before.keys() | after.keys()
    def absolute(pred):
        return sum(abs(pred.get(p, 0) - actual.get(p, 0)) for p in ids)
    return dict(players=len(ids), baseline_error=absolute(before), adjusted_error=absolute(after))


def build_reports(rows, schedule, players, reports, *, observed=None, evaluate=True,
                  projected=False, received_by=None, report_hour=16, min_lead_minutes=30):
    """Share the projection code. Live rows require both publication and actual receipt."""
    if min_lead_minutes <= 0:
        raise ValueError("Report decisions must precede tip")
    if observed is not None:
        evaluate = False
        if set(rows.Date) != {observed.astimezone(EASTERN).date().isoformat()}:
            raise ValueError("Live reports require a single current Eastern slate")
    tips = scheduled_tips(schedule)
    with closing(sqlite3.connect(Path(reports).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        snapshots = reports_as_published(db, observed, received_by, report_hour)
    if not snapshots and (observed is not None or received_by is not None):
        return pd.DataFrame(), rows.assign(status="missing or stale report"), pd.DataFrame(), pd.DataFrame()
    if not snapshots:
        raise ValueError("No usable afternoon reports")
    first = (date.fromisoformat(min(snapshots)) - timedelta(days=60)).isoformat()
    history, affiliation = defaultdict(lambda: deque(maxlen=10)), {}
    vectors, audit, rotations, player_rows = {}, [], [], []
    with closing(sqlite3.connect(Path(players).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        query, params = SQL, (first, rows.Date.max())
        if observed is not None:
            query += " AND FETCHED_AT <= ? AND GAME_DATE < ?"
            params = (*params, timestamp(observed), rows.Date.max())
        elif received_by is not None:
            query += " AND FETCHED_AT <= ?"
            params = (*params, timestamp(received_by))
        stream = groupby(db.execute(query + ORDER, params), key=lambda r: r[0])
        upcoming = next(stream, None)
        for day, slate in rows[rows.Date >= min(snapshots)].groupby("Date", sort=True):
            ordinal = date.fromisoformat(day).toordinal()
            while upcoming and upcoming[0] < day:
                played, logs = upcoming
                for (team, season), records in groupby(logs, key=lambda r: r[1:3]):
                    squad = {r[3]: r[4:] for r in records}
                    history[team].append((date.fromisoformat(played).toordinal(), season, squad))
                    affiliation.update(dict.fromkeys(squad, team))
                upcoming = next(stream, None)
            decision = observed or cutoff(day, report_hour)
            projections = []
            for game in slate.itertuples():
                h, a = team_id(game.Home), team_id(game.Away)
                tip = tips.get((day, h, a))
                info = dict(Date=day, Home=game.Home, Away=game.Away, cutoff=timestamp(decision),
                            tip=timestamp(tip) if tip else None)
                audit.append(info)
                if not tip or tip < decision + timedelta(minutes=min_lead_minutes):
                    info["status"] = "missing or early tip"
                    continue
                if day not in snapshots:
                    info["status"] = "missing report"
                    continue
                listed, published, received, digest = snapshots[day]
                info.update(published=published, fetched=received, digest=digest)
                if not (listed.get(h) and listed.get(a)):
                    info["status"] = "incomplete report"
                    continue
                home, away = (project(history[t], affiliation, t, ordinal, listed[t], evaluate=evaluate or projected)
                              for t in (h, a))
                if home is None or away is None:
                    info["status"] = "insufficient rotation or unresolved status"
                    continue
                info.update(status="eligible", matched=home[3] + away[3], listed=len(listed[h]) + len(listed[a]),
                            home_gap=ordinal - history[h][-1][0], away_gap=ordinal - history[a][-1][0])
                vectors[game.Index] = np.r_[home[0] - away[0], home[0] + away[0]]
                lead = (tip - decision).total_seconds() / 60
                projections.extend([(h, home, lead), (a, away, lead)])
            # Read the target rotation only AFTER both teams' features have been frozen.
            if not (evaluate or projected):
                continue
            actual = {}
            if evaluate and upcoming and upcoming[0] == day:
                records = list(upcoming[1])
                upcoming = (day, iter(records))
                actual = {tid: normalize_actual({r[3]: r[4:] for r in group})
                          for tid, group in groupby(records, key=lambda r: r[1])}
            for team, (_, before, after, _, known), lead in projections:
                if team in actual:
                    rotations.append(dict(Date=day, team=team, **minute_errors(actual[team], before, after)))
                for record in known:
                    actual_minutes = actual[team].get(record["pid"], 0.) if team in actual else np.nan
                    player_rows.append(dict(**record, Date=day, lead_minutes=lead, actual=actual_minutes))
    columns = COLUMNS + [c + "_sum" for c in COLUMNS]
    features = pd.DataFrame.from_dict(vectors, orient="index", columns=columns)
    return features, pd.DataFrame(audit), pd.DataFrame(rotations), pd.DataFrame(player_rows)
