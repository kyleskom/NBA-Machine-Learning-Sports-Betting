"""Recover official NBA rotation and play-by-play pairs for locally verified games.

Import the player logs first. Re-run the same command after interruptions.
Use --audit to count usable pairs separately from raw cached responses.
"""
import argparse
from contextlib import closing, contextmanager, nullcontext
import csv
from datetime import date, datetime, timedelta, timezone
import gzip
import io
import json
from pathlib import Path
import sqlite3
import sys
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.Players.http import FeedError, get_json_with_metadata
from src.Players.store import DB_PATH, connect, timestamp
from src.Utils.tools import data_headers


@contextmanager
def exclusive(path):
    """Match the scheduler's single-worker lock. The OS releases it on exit."""
    import fcntl
    with Path(str(path.resolve()) + ".lineups.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _fetch(name, fields):
    for attempt in range(3):
        try:
            doc, raw, _ = get_json_with_metadata(
                "https://stats.nba.com/stats/" + name, params=fields,
                headers=data_headers, attempts=1, timeout=15)
            return doc, zlib.compress(raw)
        except FeedError as exc:
            response = getattr(exc.__cause__, "response", None)
            status = getattr(response, "status_code", 0)
            if attempt == 2 or (400 <= status < 500 and status != 429):
                raise
            wait = (30 if status == 429 else 2) * 2**attempt
            retry = getattr(response, "headers", {}).get("Retry-After")
            if retry:
                if not retry.isdigit() or int(retry) > 600:
                    raise
                wait = max(wait, int(retry))
            time.sleep(wait)


def _source(name, fields, year, archive, offline):
    """Read the same NBA Stats response from a season mirror or the live endpoint."""
    if archive is not None:
        path = archive / name / year / (fields["GameID"] + ".json")
        if path.is_file():
            raw = path.read_bytes()
            doc = json.loads(raw)
            if name != "gamerotation" or (doc["resultSets"] and all(t["rowSet"] for t in doc["resultSets"])):
                return doc, zlib.compress(raw, 2), "archive"
        if offline:
            raise FileNotFoundError(name)
    doc, raw = _fetch(name, fields)
    return doc, raw, "nba"


def backfill(con, start, end, limit=None, stride=1, newest_first=False, *, archive=None, offline=False):
    """Cache both source documents atomically. Invalid pairs never enter ratings."""
    if offline and archive is None:
        raise ValueError("Offline import requires an NBA Stats archive")
    con.execute("""CREATE TABLE IF NOT EXISTS nba_lineup_sources (
        game_id TEXT PRIMARY KEY REFERENCES player_game_finals(game_id),
        fingerprint TEXT NOT NULL, fetched_at TEXT NOT NULL,
        rotation BLOB NOT NULL, actions BLOB NOT NULL)""")
    games = con.execute("""
        SELECT DISTINCT l.GAME_DATE, f.game_id, f.fingerprint, l.SEASON, s.game_id
        FROM player_game_logs l JOIN player_game_finals f USING(game_id)
        LEFT JOIN nba_lineup_sources s ON s.game_id = f.game_id AND s.fingerprint = f.fingerprint
        WHERE l.GAME_DATE BETWEEN ? AND ? AND l.SOURCE = 'nba'
        ORDER BY l.GAME_DATE, f.game_id
    """, (start.isoformat(), end.isoformat())).fetchall()
    pending = [row[:4] for row in games[::stride] if row[4] is None]
    if newest_first:
        pending.reverse()
    consecutive = 0
    for day, game_id, fingerprint, season in pending[:limit]:
        gid = game_id.removeprefix("nba:")
        if not gid.isdigit():
            raise ValueError("Invalid NBA game ID")
        year = str(int(season[:4]) + 1)
        try:
            data = []
            sources = {}
            for name, fields in (("gamerotation", dict(GameID=gid, LeagueID="00")),
                                 ("playbyplayv3", dict(EndPeriod=10, GameID=gid, StartPeriod=1))):
                doc, raw, source = _source(name, fields, year, archive, offline)
                sources[name] = source
                data.append(raw)
                if name == "gamerotation":
                    if (doc["parameters"]["GameID"] != gid or not doc["resultSets"]
                            or not all(t["rowSet"] for t in doc["resultSets"])):
                        raise ValueError("Missing or mismatched rotations")
                elif doc["game"]["gameId"] != gid or not doc["game"]["actions"]:
                    raise ValueError("Missing or mismatched actions")
                if source == "nba":
                    time.sleep(0.5)
            with con:
                con.execute("INSERT OR REPLACE INTO nba_lineup_sources VALUES(?,?,?,?,?)",
                            (game_id, fingerprint, timestamp(datetime.now(timezone.utc)), *data))
            consecutive = 0
            yield dict(date=day, game_id=game_id, status="cached", **sources)
        except FileNotFoundError as exc:
            yield dict(date=day, game_id=game_id, status="missing", reason=str(exc))
        except (FeedError, KeyError, TypeError, ValueError) as exc:
            consecutive += 1
            response = getattr(exc.__cause__, "response", None)
            code = getattr(response, "status_code", None)
            stop = code in (401, 403, 429) or (not offline and consecutive >= 5)
            yield dict(date=day, game_id=game_id, status="failed", reason=str(exc),
                       http_status=code, stopped=stop)
            if stop:
                return
            if not offline:
                time.sleep(0.5)


@contextmanager
def matchup_file(path):
    """Make a reproducible, compact export without modifying the raw sources."""
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as stream, io.TextIOWrapper(stream) as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["game_id", "date", "home", "away", "offense",
                         "attackers", "defenders", "possessions", "points"])
        yield writer


def audit(con, start, end, export=None):
    from src.forecast.lineups import matchups, verified_games
    verified = con.execute("""SELECT COUNT(DISTINCT game_id) FROM player_game_logs
                              JOIN player_game_finals USING(game_id)
                              WHERE SOURCE='nba' AND GAME_DATE BETWEEN ? AND ?""",
                           (start.isoformat(), end.isoformat())).fetchone()[0]
    errors = {}
    accepted = possessions = 0
    with matchup_file(export) if export else nullcontext() as writer:
        for gid, day, sides, data in verified_games(con, end + timedelta(days=1), errors=errors, start=start):
            accepted += 1
            possessions += len(data)
            if writer:
                for team, attack, defense, count, points in matchups(data):
                    writer.writerow([gid, day, *sides, team, " ".join(attack), " ".join(defense), count, points])
    return dict(verified=verified, uncached=verified - accepted - len(errors),
                accepted=accepted, possessions=possessions, rejected=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--limit", type=int, help="Maximum number of uncached games")
    parser.add_argument("--stride", type=int, default=1, help="Every Nth verified game, before cache filtering")
    parser.add_argument("--newest-first", action="store_true")
    parser.add_argument("--archive", type=Path, help="NBA Stats JSON root containing gamerotation/ and playbyplayv3/")
    parser.add_argument("--offline", action="store_true", help="Skip gaps in the mirror instead of fetching them")
    parser.add_argument("--audit", action="store_true", help="Check cached pairs locally, without downloading")
    parser.add_argument("--export", type=Path, help="With --audit, export validated matchups to a .csv.gz file")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    if args.export and (not args.audit or not args.export.name.endswith(".csv.gz")):
        parser.error("--export requires --audit and a .csv.gz output path")
    if args.offline and args.archive is None:
        parser.error("--offline requires --archive")
    if args.archive is not None and not args.archive.is_dir():
        parser.error("NBA Stats archive directory does not exist")
    if args.start > args.end or args.end == date.max or args.stride < 1 or args.limit is not None and args.limit < 1:
        parser.error("Use ascending dates and a positive limit and stride")
    failures = 0
    if args.audit:
        with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            report = audit(con, args.start, args.end, args.export)
        print(json.dumps(report))
        return int(bool(report["rejected"] or report["uncached"]))
    try:
        with exclusive(args.db), closing(connect(args.db)) as con:
            con.execute("PRAGMA busy_timeout = 60000")
            for result in backfill(con, args.start, args.end, args.limit, args.stride, args.newest_first,
                                   archive=args.archive, offline=args.offline):
                failures += result["status"] != "cached"
                print(json.dumps(result), flush=True)
    except BlockingIOError:
        parser.exit(1, "An NBA lineup backfill is already running for this database.\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
