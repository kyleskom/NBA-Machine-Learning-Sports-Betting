"""Rebuild historical days-rest columns. Write a new .rest.sqlite copy by default."""

import pandas as pd

from .common import identifier
from .legacy_dates import parse_rest_date
from .repair import DB_PATH, DEFAULT_DATASETS, repair_database, run_cli


def get_date(date_string):
    try:
        return parse_rest_date(str(date_string))
    except (AttributeError, ValueError):  # Assign 9 to an unrecognized date.
        return None


def clamp_days_rest(days):
    return 9 if days <= 0 else min(days, 9)


def days_since_game(team, day, last_played):
    if day is None:
        return 9
    previous = last_played.get(team)
    last_played[team] = day
    return 10 if previous is None else clamp_days_rest((day - previous).days)


def add_days_rest_to_dataset(con, dataset):
    frame = pd.read_sql_query(f"SELECT * FROM {identifier(dataset)}", con)
    if frame.empty:
        print(f"No rows found in {dataset}.")
        return
    last_played = {}
    rest = []
    for row in frame.itertuples(index=False):
        day = get_date(row.Date)
        rest.append((
            days_since_game(row.Home, day, last_played),
            days_since_game(row.Away, day, last_played),
        ))
    frame["Days_Rest_Home"], frame["Days_Rest_Away"] = zip(*rest)
    frame.to_sql(dataset, con, if_exists="replace", index=False)


def main(datasets=DEFAULT_DATASETS, database=DB_PATH, output=None, in_place=False):
    repair_database(database, datasets, {"Date", "Home", "Away"},
                    add_days_rest_to_dataset, "rest", output, in_place)


def cli():
    run_cli(main, __doc__)
