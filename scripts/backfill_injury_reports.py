"""Recover one official NBA afternoon injury PDF per scheduled Eastern date."""
import argparse
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.Players import nba_reports as nba
from src.Players.archive import backfill, recover, schedule, slots
from src.Players.store import connect
from src.forecast import ROOT

ARCHIVE = ROOT / "Data/Backtests/deep-dive/reports.sqlite"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--db", type=Path, default=ARCHIVE)
    parser.add_argument("--report-hour", type=int, choices=[13, 16], default=16,
                        help="Eastern hour of the historical :30 slot (default 16)")
    parser.add_argument("--include-player-dates", action="store_true",
                        help="Also try dates with validated NBA player logs in the selected database")
    args = parser.parse_args()
    if not args.start <= args.end <= nba.utc_now().astimezone(nba.EASTERN).date():
        parser.error("Use ascending past dates")
    failures = 0
    with closing(connect(args.db)) as con:
        for result in backfill(con, args.start, args.end, include_player_dates=args.include_player_dates,
                               report_hour=args.report_hour):
            print(json.dumps(result), flush=True)
            failures += result["status"] in ("missing", "invalid")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
