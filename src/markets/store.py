"""Optional append-only SBR archive. No writes to training or paper databases."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from src.DataProviders import SbrOddsProvider
from src.Players.identity import team_id
from src.forecast import EASTERN, ROOT
from .normalize import event_status, quote_rows, stamp, utc

DB_PATH = ROOT / "Data" / "market_observations.sqlite"
PARSER = "sbr-scoreboard-v1"


def connect(path=DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY, day TEXT NOT NULL, received_at TEXT NOT NULL,
            outcome TEXT NOT NULL, parser_version TEXT NOT NULL, source_hash TEXT NOT NULL,
            raw_json TEXT NOT NULL, schedule_json TEXT, rejected INTEGER NOT NULL,
            UNIQUE(day, received_at));
        CREATE TABLE IF NOT EXISTS events (
            request_id INTEGER REFERENCES requests, game_id TEXT NOT NULL,
            season TEXT NOT NULL, phase TEXT, home_id INTEGER NOT NULL, away_id INTEGER NOT NULL,
            venue_id TEXT, scheduled_tip_utc TEXT NOT NULL, status TEXT NOT NULL,
            home_score INTEGER, away_score INTEGER, match_id TEXT, provider_id TEXT,
            previous_request INTEGER REFERENCES requests,
            PRIMARY KEY(request_id, game_id));
        CREATE INDEX IF NOT EXISTS event_history ON events(game_id, request_id);
        CREATE INDEX IF NOT EXISTS event_provider ON events(provider_id);
        CREATE INDEX IF NOT EXISTS event_match ON events(match_id);
        CREATE TABLE IF NOT EXISTS quotes (
            request_id INTEGER, game_id TEXT, book TEXT NOT NULL, market TEXT NOT NULL,
            period TEXT NOT NULL, side TEXT NOT NULL, line REAL, american_price REAL,
            provider_time TEXT, status TEXT NOT NULL, received_at TEXT NOT NULL, source_hash TEXT NOT NULL,
            FOREIGN KEY(request_id,game_id) REFERENCES events(request_id,game_id),
            PRIMARY KEY(request_id,game_id,book,market,period,side));
    """)
    return con


def _year(day):
    return day.year if day.month >= 7 else day.year - 1


def calendar(day):
    """Bundled season fixtures by Eastern slate, excluding score columns."""
    path = ROOT / "Data" / f"nba-{_year(day)}-UTC.csv"
    if not path.exists():
        return None
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            tip = datetime.strptime(row["Date"], "%d/%m/%Y %H:%M").replace(tzinfo=timezone.utc)
            slate = rows.setdefault(tip.astimezone(EASTERN).date(), [])
            slate.append(dict(home_team=row["Home Team"], away_team=row["Away Team"],
                              match_id=row["Match Number"], venue_id=row["Location"], date=stamp(tip)))
    return rows


def schedule(day):
    fixtures = calendar(day)
    return fixtures.get(day, []) if fixtures is not None else None


def _index(rows, day):
    indexed, rejected = {}, 0
    for row in rows:
        try:
            home, away = (team_id(row[key]) for key in ("home_team", "away_team"))
            if home == away or utc(row["date"]).astimezone(EASTERN).date() != day:
                raise ValueError
        except (TypeError, KeyError, ValueError):
            rejected += 1
            continue
        key = (home, away)
        if key in indexed and indexed[key] != row:
            indexed[key] = None  # quarantine conflicting matchups
            rejected += 1
        else:
            indexed[key] = row
    return {key: row for key, row in indexed.items() if row is not None}, rejected


def _identity(con, day, home, away, match_id, provider_id, received):
    # Same fallback key as 2026/major src/Storage/normalized.py. A reschedule
    # can cross dates only via an explicit match number or provider event ID.
    key = f"{day}:{home}:{away}".encode()
    gid = f"legacy:{hashlib.sha256(key).hexdigest()[:24]}"
    previous = con.execute("""
        SELECT game_id, request_id, day FROM events e JOIN requests r ON r.id=e.request_id
        WHERE (game_id=? OR match_id=? OR provider_id=? OR day=?)
          AND home_id=? AND away_id=? AND received_at<?
        ORDER BY received_at DESC LIMIT 1
    """, (gid, match_id, provider_id, day.isoformat(), home, away, received)).fetchone()
    return tuple(previous) if previous else (gid, None, None)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def ingest(con, day, games, received_at, *, scheduled=None, failed=False):
    """Append one dated scoreboard result. Retrying the same receipt is a no-op."""
    received = stamp(received_at)
    raw = _json(games)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    if scheduled is None:
        scheduled = schedule(day)
    fixtures, missed = _index(scheduled or [], day)
    board, rejected = _index(games, day)
    for home, away in list(board):
        if (away, home) in fixtures:
            del board[home, away]
            rejected += 1
    if failed:
        outcome = "provider_failure"
    elif not games:
        outcome = "empty_slate" if scheduled == [] else "empty_unverified"
    elif rejected or missed or fixtures.keys() - board.keys():
        outcome = "partial"
    else:
        outcome = "ok"
    year = _year(day)
    season = f"{year}-{str(year + 1)[-2:]}"
    with con:
        cursor = con.execute("""INSERT INTO requests
            (day,received_at,outcome,parser_version,source_hash,raw_json,schedule_json,rejected)
            VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(day,received_at) DO NOTHING""",
            (day.isoformat(), received, outcome, PARSER, digest, raw,
             _json(scheduled) if scheduled is not None else None, rejected + missed))
        if cursor.rowcount:
            rid = cursor.lastrowid
            for home, away in sorted(fixtures.keys() | board.keys()):
                fixture = fixtures.get((home, away), {})
                game = board.get((home, away), {})
                match_id = f"{season}:{fixture['match_id']}" if fixture.get("match_id") else None
                provider_id = game.get("game_id", game.get("gameId"))
                if provider_id is not None:
                    provider_id = f"{game.get('source', 'sbr')}:{provider_id}"
                gid, previous, prior_day = _identity(con, day, home, away, match_id, provider_id, received)
                if not game and prior_day and prior_day != day.isoformat():
                    continue  # a stale fixture alone cannot undo an observed move
                tip = stamp((game or fixture)["date"])
                status, hs, aws = event_status(game)
                if not game:
                    status = "provider_failure" if failed else "missing"
                con.execute("""INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (rid, gid, season, fixture.get("phase"), home, away, fixture.get("venue_id"),
                     tip, status, hs, aws, match_id, provider_id, previous))
                con.executemany("""INSERT INTO quotes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    ((rid, gid, *row, received, digest) for row in quote_rows(game, received, status, tip)))
        result = dict(con.execute("""SELECT id,day,received_at,outcome,source_hash,rejected,
            (SELECT COUNT(*) FROM events WHERE request_id=r.id) AS games,
            (SELECT COUNT(*) FROM events WHERE request_id=r.id AND status='missing') AS missing,
            (SELECT COUNT(*) FROM quotes WHERE request_id=r.id) AS sides
            FROM requests r WHERE day=? AND received_at=?""", (day.isoformat(), received)).fetchone())
        if result["source_hash"] != digest or failed != (result["outcome"] == "provider_failure"):
            raise ValueError("Conflicting responses for the same receipt")
    return result


def collect(con, day):
    """One bounded scoreboard call per slate, regardless of the number of books."""
    try:
        games = SbrOddsProvider.scoreboard(day)
    except (RuntimeError, ValueError):
        return ingest(con, day, [], datetime.now(timezone.utc), failed=True)
    return ingest(con, day, games, datetime.now(timezone.utc))
