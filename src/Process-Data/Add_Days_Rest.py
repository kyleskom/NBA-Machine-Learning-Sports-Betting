import argparse
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "Data" / "OddsData.sqlite"
DATE_FORMAT = "%Y-%m-%d"
DEFAULT_DATASETS = [f"odds_{year}-{(year + 1) % 100:02d}" for year in range(2007, 2023)]


def get_date(date_string):
    match = re.search(r"(\d+)-\d+-(\d\d)(\d\d)", str(date_string))
    if not match:
        return None
    year1, month, day = match.groups()
    year = year1 if int(month) > 8 else int(year1) + 1
    return datetime.strptime(f"{year}-{month}-{day}", DATE_FORMAT)


def clamp_days_rest(days):
    if days <= 0:
        return 9
    return min(days, 9)


def add_days_rest_to_dataset(con, dataset):
    data = pd.read_sql_query(f'SELECT * FROM "{dataset}"', con)
    if data.empty:
        print(f"No rows found in {dataset}.")
        return
    if not {"Home", "Away", "Date"}.issubset(data):
        print(f"Missing required columns in {dataset}.")
        return

    last = {}
    rest = {"Home": [], "Away": []}
    for raw, home, away in data[["Date", "Home", "Away"]].itertuples(index=False, name=None):
        day = get_date(raw)
        for side, team in (("Home", home), ("Away", away)):
            if day is None:
                rest[side].append(9)
                continue
            previous = last.get(team)
            rest[side].append(10 if previous is None else clamp_days_rest((day - previous).days))
            last[team] = day

    for side, days in rest.items():
        data[f"Days_Rest_{side}"] = days
    data.to_sql(dataset, con, if_exists="replace", index=False)


def main(datasets):
    from tqdm import tqdm

    with sqlite3.connect(DB_PATH) as con:
        for dataset in tqdm(datasets):
            add_days_rest_to_dataset(con, dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add days-rest columns to odds tables.")
    parser.add_argument(
        "--datasets",
        help="Comma-separated list of odds tables (default: all configured).",
    )
    args = parser.parse_args()
    datasets = DEFAULT_DATASETS
    if args.datasets:
        datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    main(datasets)
