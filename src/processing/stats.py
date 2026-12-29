"""Collect NBA daily team statistics for current updates and historical backfills."""

import random
import sqlite3
import time
from contextlib import closing
from datetime import date

import pandas as pd

from src.paths import DATA_DIR
from src.Utils.tools import get_json_data, to_data_frame
from .common import (
    collection_parser, collection_window, get_table_dates, iter_dates,
    load_config, season_bounds, season_on, selected_seasons,
)

DB_PATH = DATA_DIR / "TeamData.sqlite"
MAX_RETRIES = 3


def select_current_season(config, today):
    return season_on(config["get-data"], today)


def fetch_data(url, date_pointer, start_year, season_key):
    request_url = url.format(
        date_pointer.month, date_pointer.day, start_year, date_pointer.year, season_key
    )
    for attempt in range(MAX_RETRIES):
        frame = to_data_frame(get_json_data(request_url))
        if not frame.empty:
            return frame
        if attempt + 1 < MAX_RETRIES:
            time.sleep(random.uniform(1, 3))
    return pd.DataFrame()


def collect_dates(con, url, season_key, settings, dates, existing_dates):
    for day in dates:
        print("Getting data:", day)
        frame = fetch_data(url, day, settings["start_year"], season_key)
        if frame.empty:
            print("No data returned for:", day)
            continue
        frame["Date"] = day.isoformat()
        frame.to_sql(day.isoformat(), con, if_exists="replace", index=False)
        existing_dates.add(day)
        time.sleep(random.randint(1, 3))


def backfill_season(con, url, season_key, value, existing_dates, today):
    start, end = collection_window(value, today, backfill=True)
    missing = [day for day in iter_dates(start, end) if day not in existing_dates]
    if not missing:
        print(f"No missing dates for season {season_key}.")
        return
    print(f"Backfilling {len(missing)} dates for season {season_key}.")
    collect_dates(con, url, season_key, value, missing, existing_dates)


def main(config=None, db_path=DB_PATH, today=None, backfill=False, season=None):
    if config is None:
        config = load_config()
    today = today or date.today()
    with closing(sqlite3.connect(db_path)) as con:
        existing = set(get_table_dates(con))
        for key, settings in selected_seasons(config["get-data"], today, backfill, season):
            if backfill:
                backfill_season(con, config["data_url"], key, settings, existing, today)
                continue

            season_start, _ = season_bounds(settings)
            current = [day for day in existing if season_start <= day <= today]
            start, end = collection_window(settings, today, False, current)
            if start > end:
                print("No new dates to fetch. Latest date:", max(current, default=None))
                continue
            collect_dates(con, config["data_url"], key, settings, iter_dates(start, end), existing)


def cli():
    parser = collection_parser(__doc__)
    main(**vars(parser.parse_args()))
