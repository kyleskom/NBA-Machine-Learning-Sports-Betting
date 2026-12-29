"""Build the original training table or a separate pregame dataset."""

import argparse
import sqlite3
from bisect import bisect_left
from collections import Counter
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.paths import CONFIG_PATH, DATA_DIR
from src.Utils.Dictionaries import (
    canonical_team, team_positions, team_index_07, team_index_08,
    team_index_12, team_index_13, team_index_14, team_index_current,
)
from .common import get_table_dates, identifier, load_config, open_readonly, season_bounds, table_exists
from .reconcile import season_odds, select_odds_table

ODDS_DB_PATH = DATA_DIR / "OddsData.sqlite"
TEAMS_DB_PATH = DATA_DIR / "TeamData.sqlite"
OUTPUT_DB_PATH = DATA_DIR / "dataset.sqlite"
OUTPUT_TABLE = "dataset_2012-26"
PREGAME_TABLE = "dataset_pregame_v1"

TEAM_INDEX_BY_SEASON = {
    "2007-08": team_index_07,
    **dict.fromkeys(("2008-09", "2009-10", "2010-11", "2011-12"), team_index_08),
    "2012-13": team_index_12,
    "2013-14": team_index_13,
}


def get_team_index_map(season_key):
    if season_key in TEAM_INDEX_BY_SEASON:
        return TEAM_INDEX_BY_SEASON[season_key]
    try:
        start_year = int(season_key.split("-")[0])
    except ValueError:
        return team_index_current
    return team_index_current if start_year >= 2022 else team_index_14


def normalize_date(value):
    if isinstance(value, datetime):
        return value.date().isoformat()
    return str(value)


def fetch_team_table(con, date_str):
    if not table_exists(con, date_str):
        return None
    return pd.read_sql_query(f"SELECT * FROM {identifier(date_str)}", con)


def matchup(home, away):
    return {**home, **{f"{column}.1": value for column, value in away.items()}}


def build_game_features(team_df, home_team, away_team, index_map):
    """Compatibility adapter for callers working with the old positional maps."""
    if len(team_df) != 30 or home_team not in index_map or away_team not in index_map:
        return None
    home = team_df.iloc[index_map[home_team]].to_dict()
    away = team_df.iloc[index_map[away_team]].to_dict()
    return pd.Series(matchup(home, away))


def prior_snapshot(dates, game_day, start):
    """Never use the game's own cumulative totals, or a prior season."""
    index = bisect_left(dates, game_day) - 1
    return dates[index] if index >= 0 and dates[index] >= start else None


def snapshot_teams(con, day, index_map, pregame):
    frame = fetch_team_table(con, day)
    if frame is None or len(frame) != 30:
        return {}
    if pregame:
        if not {"TEAM_NAME", "TEAM_ID", "Date"}.issubset(frame):
            raise ValueError(f"Missing team identity or date in snapshot {day}")
        if not frame["Date"].eq(day).all():
            raise ValueError(f"Stats dates disagree with snapshot {day}")
        if frame["TEAM_ID"].isna().any() or not frame["TEAM_ID"].is_unique:
            raise ValueError(f"Missing or ambiguous team ID in snapshot {day}")
        index_map = team_positions(frame["TEAM_NAME"])
        frame = frame.drop(columns=["index"], errors="ignore")
    records = frame.drop(columns=["TEAM_ID"], errors="ignore").to_dict("records")
    return {name: records[position] for name, position in index_map.items()}


def game_record(home, away, row, snapshot_day=None):
    record = matchup(home, away)
    if snapshot_day is not None:
        record.update({"Date": row.Date, "Date.1": row.Date, "SnapshotDate": snapshot_day})
    cover = 2  # Push
    if row.Points < row.OU:
        cover = 0
    elif row.Points > row.OU:
        cover = 1
    record.update({
        "Score": row.Points,
        "Home-Team-Win": int(row.Win_Margin > 0),
        "OU": row.OU,
        "OU-Cover": cover,
        "Days-Rest-Home": row.Days_Rest_Home,
        "Days-Rest-Away": row.Days_Rest_Away,
    })
    return record


def season_games(con, odds, season, settings, snapshot_dates):
    pregame = snapshot_dates is not None
    if pregame:
        start, end = season_bounds(settings)
    index_map = get_team_index_map(season)
    skipped = Counter()
    last_day = None
    for row in odds.itertuples(index=False):
        day = normalize_date(row.Date)
        home, away = row.Home, row.Away
        if pregame:
            game_day = date.fromisoformat(day)
            if not start <= game_day <= end:
                skipped["outside season"] += 1
                continue
            snapshot = prior_snapshot(snapshot_dates, game_day, start)
            if not snapshot:
                skipped["no prior snapshot"] += 1
                continue
            day = snapshot.isoformat()
            home, away = canonical_team(home), canonical_team(away)
        if day != last_day:
            teams = snapshot_teams(con, day, index_map, pregame)
            last_day = day
        if home not in teams or away not in teams:
            skipped["missing team or incomplete snapshot"] += 1
            continue
        yield game_record(teams[home], teams[away], row, day if pregame else None)
    if skipped:
        print(f"{season} skipped: {dict(skipped)}")


def write_dataset(frame, path, table):
    """Publish only after every row has been converted and inserted."""
    staging = f"building_{uuid4().hex}"
    with closing(sqlite3.connect(path)) as con:
        frame.to_sql(staging, con, index=False)
        with con:
            con.execute("BEGIN IMMEDIATE")
            con.execute(f"DROP TABLE IF EXISTS {identifier(table)}")
            con.execute(f"ALTER TABLE {identifier(staging)} RENAME TO {identifier(table)}")


def main(*, config=CONFIG_PATH, odds_db=ODDS_DB_PATH, teams_db=TEAMS_DB_PATH,
         output=OUTPUT_DB_PATH, pregame=False, odds_report=None):
    if Path(output).resolve() in {Path(odds_db).resolve(), Path(teams_db).resolve()}:
        raise ValueError("Choose an output database separate from both inputs.")
    report = [] if odds_report else None
    records = []
    with closing(open_readonly(odds_db)) as odds_con, closing(open_readonly(teams_db)) as teams_con:
        dates = sorted(get_table_dates(teams_con)) if pregame else None
        for season, settings in load_config(config)["create-games"].items():
            print(season)
            odds = season_odds(odds_con, season, pregame, report)
            records.extend(season_games(teams_con, odds, season, settings, dates))

    if odds_report:
        pd.DataFrame(report).to_csv(odds_report, index=False, mode="x")
    if not records:
        print("No game rows produced. Check odds and team tables.")
        return
    frame = pd.DataFrame.from_records(records)
    for column in frame:
        if "TEAM_" not in column and "Date" not in column:
            frame[column] = frame[column].astype(float)
    if pregame:
        frame = frame.sort_values("Date", kind="stable")
    table = PREGAME_TABLE if pregame else OUTPUT_TABLE
    write_dataset(frame, output, table)
    print(f"Wrote {len(frame)} games to {table}.")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--odds-db", type=Path, default=ODDS_DB_PATH)
    parser.add_argument("--teams-db", type=Path, default=TEAMS_DB_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DB_PATH, help="Output SQLite database.")
    parser.add_argument("--pregame", action="store_true",
                        help=f"Use verified earlier team snapshots and write {PREGAME_TABLE}.")
    parser.add_argument("--odds-report", type=Path, help="Create a new per-game odds comparison CSV.")
    main(**vars(parser.parse_args()))
