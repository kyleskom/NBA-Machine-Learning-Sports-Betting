import argparse
import os
import random
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import toml

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(1, os.fspath(BASE_DIR))

from src.Utils.Data_Validation import canonical_team  # noqa: E402
from src.Utils.tools import get_json_data, to_data_frame  # noqa: E402

CONFIG_PATH = BASE_DIR / "config.toml"
DB_PATH = BASE_DIR / "Data" / "TeamData.sqlite"
MIN_DELAY_SECONDS = 1
MAX_DELAY_SECONDS = 3
MAX_RETRIES = 3


def load_config():
    return toml.load(CONFIG_PATH)


def iter_dates(start_date, end_date):
    date_pointer = start_date
    while date_pointer <= end_date:
        yield date_pointer
        date_pointer += timedelta(days=1)


def select_current_season(config, today):
    for season_key, value in config["get-data"].items():
        start_date = datetime.strptime(value["start_date"], "%Y-%m-%d").date()
        end_date = datetime.strptime(value["end_date"], "%Y-%m-%d").date()
        if start_date <= today <= end_date:
            return season_key, value, start_date, end_date
    return None, None, None, None


def get_table_dates(con):
    table_dates = []
    cursor = con.execute("SELECT name FROM sqlite_master WHERE type='table'")
    for (name,) in cursor.fetchall():
        try:
            table_dates.append(datetime.strptime(name, "%Y-%m-%d").date())
        except ValueError:
            continue
    return table_dates


def fetch_data(url, date_pointer, start_year, season_key):
    target = url.format(date_pointer.month, date_pointer.day, start_year, date_pointer.year, season_key)
    required = {"TEAM_ID", "TEAM_NAME", "GP", "W", "L", "PTS"}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = to_data_frame(get_json_data(target))
            if (not df.empty and required.issubset(df) and not df.isna().any().any()
                    and df.TEAM_ID.is_unique and df.TEAM_NAME.map(canonical_team).is_unique
                    and df.GP.eq(df.W + df.L).all()):
                return df
        except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
            print(f"Failed to read {date_pointer} on attempt {attempt}: {exc}")
        if attempt < MAX_RETRIES:
            time.sleep(random.uniform(MIN_DELAY_SECONDS, MAX_DELAY_SECONDS))
    return pd.DataFrame()


def backfill_season(con, url, season_key, value, existing_dates, today):
    start_date = datetime.strptime(value["start_date"], "%Y-%m-%d").date()
    end_date = datetime.strptime(value["end_date"], "%Y-%m-%d").date()
    fetch_end = min(today - timedelta(days=1), end_date)
    missing_dates = [
        date_pointer
        for date_pointer in iter_dates(start_date, fetch_end)
        if date_pointer not in existing_dates
    ]

    if not missing_dates:
        print(f"No missing dates for season {season_key}.")
        return

    print(f"Backfilling {len(missing_dates)} dates for season {season_key}.")
    for date_pointer in missing_dates:
        print("Getting data:", date_pointer)
        df = fetch_data(url, date_pointer, value["start_year"], season_key)
        if df.empty:
            print("No data returned for:", date_pointer)
            continue

        table_name = date_pointer.strftime("%Y-%m-%d")
        df["Date"] = table_name
        df.to_sql(table_name, con, if_exists="fail", index=False)
        existing_dates.add(date_pointer)

        time.sleep(random.randint(MIN_DELAY_SECONDS, MAX_DELAY_SECONDS))


def main(config=None, db_path=DB_PATH, today=None, backfill=False, season=None):
    if config is None:
        config = load_config()
    if today is None:
        # Allow late Western games to finish before archiving the previous day.
        today = (datetime.now(ZoneInfo("America/New_York")) - timedelta(hours=5)).date()
    seasons = config["get-data"]
    if season and season not in seasons:
        raise ValueError(f"Unknown season {season}")
    if backfill:
        keys = [season] if season else seasons.keys()
    else:
        key = select_current_season(config, today - timedelta(days=1))[0]
        if not key:
            print("No completed game day in configured seasons:", today)
            return
        keys = [key]
    with sqlite3.connect(db_path) as con:
        existing_dates = set(get_table_dates(con))
        for key in keys:
            backfill_season(con, config["data_url"], key, seasons[key], existing_dates, today)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NBA team stats data.")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Fetch all missing dates for seasons in config.toml.",
    )
    parser.add_argument(
        "--season",
        help="Limit backfill to a single season key (e.g. 2025-26).",
    )
    args = parser.parse_args()
    main(backfill=args.backfill, season=args.season)
