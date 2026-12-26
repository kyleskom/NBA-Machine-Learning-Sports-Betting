"""Run offline data checks. Exit 1 means findings need review; 2 means audit failure."""

import argparse
import json
import sqlite3
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from src.Utils.Data_Validation import audit_databases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "Data")
    parser.add_argument("--dates-per-year", type=int, default=4)
    parser.add_argument("--dataset", action="append", help="Table to audit; repeat for several (default: all dataset tables)")
    parser.add_argument("--report", type=Path, help="Write full JSON findings and sampled dates")
    args = parser.parse_args()
    if args.dates_per_year < 2:
        parser.error("--dates-per-year must be at least 2")
    try:
        report = audit_databases(args.data_dir, args.dates_per_year, args.dataset)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 2
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Checked {report['game_rows_checked']} game rows and {len(report['team_snapshot_dates_checked'])} sampled snapshot dates")
    print("Sampled calendar years: " + ", ".join(report["coverage"]["odds"]))
    print(json.dumps(report["issue_counts"], indent=2))
    for issue in report["issues"][:10]:
        print(json.dumps(issue))
    return int(bool(report["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
