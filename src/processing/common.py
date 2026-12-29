"""Shared season selection and SQLite helpers for the historical commands."""

import argparse
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import toml

from src.paths import CONFIG_PATH


def load_config(path=CONFIG_PATH):
    return toml.load(path)


def iter_dates(start_date, end_date):
    while start_date <= end_date:
        yield start_date
        start_date += timedelta(days=1)


def parse_date_value(value):
    if isinstance(value, datetime):
        return value.date()
    try:
        return datetime.fromisoformat(str(value)).date()
    except ValueError:
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(str(value), fmt).date()
            except ValueError:
                continue
    return None


def season_bounds(settings):
    # Old config entries include months such as "6" instead of "06".
    start = datetime.strptime(settings["start_date"], "%Y-%m-%d").date()
    end = datetime.strptime(settings["end_date"], "%Y-%m-%d").date()
    return start, end


def season_on(seasons, today):
    for key, settings in seasons.items():
        start, end = season_bounds(settings)
        if start <= today <= end:
            return key, settings, start, end
    return None, None, None, None


def selected_seasons(seasons, today, backfill, season):
    if backfill:
        if not season:
            yield from seasons.items()
        elif season in seasons:
            yield season, seasons[season]
        else:
            print("Season not found in config:", season)
        return

    key, settings, _, _ = season_on(seasons, today)
    if key:
        yield key, settings
    else:
        print("No current season found for today:", today)


def collection_window(settings, today, backfill, existing_dates=()):
    """Backfill replays the season through yesterday. Updates resume through today."""
    start, end = season_bounds(settings)
    if backfill:
        return start, min(today - timedelta(days=1), end)
    latest = max(existing_dates, default=None)
    return (latest + timedelta(days=1) if latest else start), min(today, end)


def collection_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--backfill", action="store_true", help="Collect missing dates through yesterday.")
    parser.add_argument("--season", help="Limit backfill to a single season key (e.g. 2025-26).")
    return parser


def open_readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def table_exists(con, name):
    query = "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?"
    return con.execute(query, (name,)).fetchone() is not None


def get_table_dates(con):
    days = []
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        try:
            days.append(datetime.strptime(name, "%Y-%m-%d").date())
        except ValueError:
            continue
    return days
