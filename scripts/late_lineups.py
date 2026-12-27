"""Backfill NBA 6:30 pm Eastern injury reports and export pre-tip changes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
import sys
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.Players.archive import recover
from src.Players.http import FeedError
from src.Players.store import DB_PATH, connect
from src.forecast import ROOT, availability

OUT = ROOT / "Data/Backtests/late"
REPORTS = OUT / "reports.sqlite"


def collect(day):
    with closing(sqlite3.connect(REPORTS, timeout=30)) as con:
        try:
            result = recover(con, date.fromisoformat(day), report_hour=18)
        except (FeedError, ValueError) as exc:
            result = dict(status="invalid", error=str(exc))
    if result["status"] != "cached":
        sleep(.6)
    return dict(day=day, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch days with a baseline report")
    parser.add_argument("--export", type=Path, help="Export the paired game features to .csv.gz")
    args = parser.parse_args()
    if not args.fetch and not args.export:
        parser.error("Choose --fetch or --export")
    if args.export and not args.export.name.endswith(".csv.gz"):
        parser.error("Choose a .csv.gz export")
    failures = 0
    if args.fetch:
        with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as con:
            days = sorted(availability.reports_as_published(con), reverse=True)
        connect(REPORTS).close()
        with ThreadPoolExecutor(max_workers=5) as pool:
            for result in pool.map(collect, days):
                print(json.dumps(result), flush=True)
                failures += result["status"] in ("invalid", "missing")
    if args.export:
        from src.forecast import late_lineups, research
        rows, x = research.frozen()
        data = late_lineups.build(rows, x, REPORTS)
        print(data.status.value_counts().to_string())
        data.to_csv(args.export, index=False, compression={"method": "gzip", "mtime": 0})
        late_lineups.load(rows, args.export)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
