"""Backfill official NBA player logs, with the newest season first.

For 2018-19 through 2024-25, run from the repository root:
    python scripts/backfill_player_logs.py --first-year 2018 --last-year 2024
"""
import argparse
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.Players.http import FeedError
from src.Players.ingest import PHASE, ingest_season
from src.Players.store import DB_PATH, connect


def backfill(con, first_year, last_year, phases=tuple(PHASE)):
    """Yield per-phase outcomes. Each successful import commits independently."""
    if not 1946 <= first_year <= last_year <= date.today().year:
        raise ValueError("Use ascending, inclusive NBA season start years")
    first = True
    for year in range(last_year, first_year - 1, -1):
        season = f"{year}-{(year + 1) % 100:02d}"
        for phase in phases:
            if not first:
                time.sleep(2)
            first = False
            scope = dict(season=season, season_type=phase)
            try:
                counts = ingest_season(con, season, phase)
            except FeedError as exc:
                yield dict(**scope, status="failed", error=str(exc))
                continue
            status = "partial" if counts["quarantined"] else "ok"
            yield dict(**scope, status=status, **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-year", required=True, type=int, help="First season start year")
    parser.add_argument("--last-year", required=True, type=int, help="Last season start year")
    parser.add_argument("--season-type", choices=PHASE, help="Default includes regular season and playoffs")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    phases = (args.season_type,) if args.season_type else tuple(PHASE)
    incomplete = False
    try:
        with closing(connect(args.db)) as con:
            for result in backfill(con, args.first_year, args.last_year, phases):
                print(json.dumps(result), flush=True)
                incomplete |= result["status"] != "ok"
    except (ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
