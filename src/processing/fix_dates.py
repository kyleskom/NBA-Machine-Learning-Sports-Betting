"""Convert historical odds dates into *_new tables in a new .dates.sqlite copy."""

import pandas as pd

from .common import identifier
from .legacy_dates import parse_legacy_date
from .repair import DB_PATH, DEFAULT_DATASETS, repair_database, run_cli


def convert_table(con, name):
    frame = pd.read_sql_query(f"SELECT * FROM {identifier(name)}", con)
    if frame.empty:
        print(f"No rows found for {name}.")
        return
    year = name.removeprefix("odds_").split("-")[0]
    seen_january = False
    dates = []
    for value in frame.Date:
        day, seen_january = parse_legacy_date(value, year, seen_january)
        if day is None:
            raise ValueError(f"Invalid legacy date in {name}: {value}")
        dates.append(day.isoformat())
    frame["Date"] = dates
    frame.drop(columns=["index", *frame.filter(regex="Unname").columns], errors="ignore").to_sql(
        f"{name}_new", con, if_exists="replace", index=False
    )


def main(datasets=DEFAULT_DATASETS, database=DB_PATH, output=None, in_place=False):
    repair_database(database, datasets, {"Date"}, convert_table, "dates", output, in_place)


def cli():
    run_cli(main, __doc__)
