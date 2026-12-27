"""Refresh official NBA reports or backfill historical afternoon snapshots."""
import argparse
from contextlib import closing
from datetime import date, datetime, timedelta
from importlib import import_module
import json

from src.DataProviders.seasons import season_bounds
from src.Players.archive import backfill
from src.Players.reports import refresh_reports
from src.Players.store import DB_PATH, connect
from src.forecast import EASTERN

stats = import_module("src.Process-Data.Get_Data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", help="Season to backfill, e.g. 2025-26")
    parser.add_argument("--backfill", action="store_true", help="Fill past scheduled dates with NBA injury PDFs")
    parser.add_argument("--db", default=DB_PATH)
    args = parser.parse_args()
    today = datetime.now(EASTERN).date()
    config = stats.load_config()
    if args.season and not args.backfill:
        parser.error("--season requires --backfill")
    with closing(connect(args.db)) as con:
        if not args.backfill:
            result = refresh_reports(con, today.isoformat())
            print(json.dumps(result, indent=2))
            return int(result["injuries"]["status"] != "updated")
        if args.season:
            season = config["get-data"].get(args.season)
            if not season:
                parser.error("Unknown season")
            start, end = season_bounds(season)
        else:
            # The verified 4:30 pm archive begins in 2021–22. Earlier reports use a separate slot.
            start, end = date(2021, 10, 1), today
        incomplete = False
        for result in backfill(con, start, min(end, today - timedelta(days=1))):
            print(json.dumps(result), flush=True)
            incomplete |= result["status"] in ("missing", "invalid")
        return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
