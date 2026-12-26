"""Recover official NBA rotation and play-by-play pairs for locally verified games.

Import the player logs first. Re-run the same command after interruptions.
Use --audit to count usable pairs separately from raw cached responses.
"""
import argparse
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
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


def backfill(con, start, end, limit=None, stride=1, newest_first=False):
    """Cache both source documents atomically. Invalid pairs never enter ratings."""
    con.execute("""CREATE TABLE IF NOT EXISTS nba_lineup_sources (
        game_id TEXT PRIMARY KEY REFERENCES player_game_finals(game_id),
        fingerprint TEXT NOT NULL, fetched_at TEXT NOT NULL,
        rotation BLOB NOT NULL, actions BLOB NOT NULL)""")
    games = con.execute("""
        SELECT DISTINCT l.GAME_DATE, f.game_id, f.fingerprint, s.game_id
        FROM player_game_logs l JOIN player_game_finals f USING(game_id)
        LEFT JOIN nba_lineup_sources s ON s.game_id = f.game_id AND s.fingerprint = f.fingerprint
        WHERE l.GAME_DATE BETWEEN ? AND ? AND l.SOURCE = 'nba'
        ORDER BY l.GAME_DATE, f.game_id
    """, (start.isoformat(), end.isoformat())).fetchall()
    pending = [row[:3] for row in games[::stride] if row[3] is None]
    if newest_first:
        pending.reverse()
    consecutive = 0
    for day, game_id, fingerprint in pending[:limit]:
        gid = game_id.removeprefix("nba:")
        try:
            data = []
            for name, fields in (("gamerotation", dict(GameID=gid, LeagueID="00")),
                                 ("playbyplayv3", dict(EndPeriod=10, GameID=gid, StartPeriod=1))):
                doc, raw = _fetch(name, fields)
                data.append(raw)
                if name == "gamerotation":
                    if doc["parameters"]["GameID"] != gid or not doc["resultSets"]:
                        raise ValueError("Missing or mismatched rotations")
                    time.sleep(0.5)
                elif doc["game"]["gameId"] != gid or not doc["game"]["actions"]:
                    raise ValueError("Missing or mismatched actions")
            with con:
                con.execute("INSERT OR REPLACE INTO nba_lineup_sources VALUES(?,?,?,?,?)",
                            (game_id, fingerprint, timestamp(datetime.now(timezone.utc)), *data))
            consecutive = 0
            yield dict(date=day, game_id=game_id, status="cached")
        except (FeedError, KeyError, TypeError, ValueError) as exc:
            consecutive += 1
            response = getattr(exc.__cause__, "response", None)
            code = getattr(response, "status_code", None)
            stop = code in (401, 403, 429) or consecutive >= 5
            yield dict(date=day, game_id=game_id, status="failed", reason=str(exc),
                       http_status=code, stopped=stop)
            if stop:
                return
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--limit", type=int, help="Maximum number of uncached games")
    parser.add_argument("--stride", type=int, default=1, help="Every Nth verified game, before cache filtering")
    parser.add_argument("--newest-first", action="store_true")
    parser.add_argument("--audit", action="store_true", help="Check cached pairs locally, without downloading")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    if args.start > args.end or args.end == date.max or args.stride < 1 or args.limit is not None and args.limit < 1:
        parser.error("Use ascending dates and a positive limit and stride")
    failures = 0
    if args.audit:
        from src.forecast.lineups import archive
        errors = {}
        with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            verified = con.execute("""SELECT COUNT(DISTINCT game_id) FROM player_game_logs
                                      JOIN player_game_finals USING(game_id)
                                      WHERE SOURCE='nba' AND GAME_DATE BETWEEN ? AND ?""",
                                   (args.start.isoformat(), args.end.isoformat())).fetchone()[0]
            counts = [len(data) for _, _, data in archive(
                con, args.end + timedelta(days=1), errors=errors, start=args.start)]
        print(json.dumps(dict(verified=verified, uncached=verified - len(counts) - len(errors),
                              accepted=len(counts), possessions=sum(counts), rejected=errors)))
        return int(bool(errors))
    try:
        with exclusive(args.db), closing(connect(args.db)) as con:
            con.execute("PRAGMA busy_timeout = 60000")
            for result in backfill(con, args.start, args.end, args.limit, args.stride, args.newest_first):
                failures += result["status"] == "failed"
                print(json.dumps(result), flush=True)
    except BlockingIOError:
        parser.exit(1, "An NBA lineup backfill is already running for this database.\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
