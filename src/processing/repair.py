"""Preflight all requested legacy tables and repair an isolated SQLite copy."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from src.paths import DATA_DIR
from .common import identifier, open_readonly, parse_date_value

DB_PATH = DATA_DIR / "OddsData.sqlite"
# Later odds tables already store calendar dates instead of season-MMDD.
DEFAULT_DATASETS = [f"odds_{year}-{(year + 1) % 100:02d}" for year in range(2007, 2023)]


def preflight(con, datasets, required):
    if not datasets:
        raise ValueError("Select at least one odds table.")
    problems = []
    for name in datasets:
        columns = {row[1] for row in con.execute(f"PRAGMA table_info({identifier(name)})")}
        if not columns:
            problems.append(f"{name}: missing table")
        elif required - columns:
            problems.append(f"{name}: missing {', '.join(sorted(required - columns))}")
        else:
            dates = con.execute(f"SELECT DISTINCT Date FROM {identifier(name)}")
            if any(parse_date_value(value) for (value,) in dates):
                problems.append(f"{name}: contains calendar dates, expected season-MMDD")
    if problems:
        raise ValueError("Repair cancelled. " + ", ".join(problems))


def repair_database(database, datasets, required, transform, suffix, output=None, in_place=False):
    database = Path(database)
    if output is not None and in_place:
        raise ValueError("Choose either an output copy or in-place repair.")
    destination = database if in_place else output or database.with_suffix(f".{suffix}.sqlite")
    with closing(sqlite3.connect(":memory:")) as working:
        with closing(open_readonly(database)) as source:
            source.backup(working)
        preflight(working, datasets, required)
        for name in datasets:
            transform(working, name)
        if not in_place:
            Path(destination).touch(exist_ok=False)
        with closing(sqlite3.connect(destination)) as target:
            working.backup(target)
    print(f"Wrote repaired odds to {destination}")


def run_cli(main, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--datasets", help="Comma-separated odds tables (default: 2007-08 through 2022-23).")
    parser.add_argument("--database", type=Path, default=DB_PATH, help="Input odds database.")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="Create a new database at this path.")
    destination.add_argument("--in-place", action="store_true", help="Publish the repaired copy over the input.")
    args = parser.parse_args()
    args.datasets = DEFAULT_DATASETS if args.datasets is None else [
        name.strip() for name in args.datasets.split(",") if name.strip()
    ]
    try:
        main(**vars(args))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
