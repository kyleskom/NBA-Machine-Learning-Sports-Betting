"""Build a separate pregame dataset without changing archived training tables."""

import argparse
import sqlite3
import sys
from bisect import bisect_left
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import toml

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(1, str(BASE_DIR))

from src.DataProviders.seasons import season_bounds, season_on
from src.Utils.rest import recent_games
from src.Utils.Data_Validation import (  # noqa: E402
    canonical_team, read_table, select_odds_table, table_names, validate_games,
)

CONFIG_PATH = BASE_DIR / "config.toml"
ODDS_DB_PATH = BASE_DIR / "Data" / "OddsData.sqlite"
TEAMS_DB_PATH = BASE_DIR / "Data" / "TeamData.sqlite"
OUTPUT_DB_PATH = BASE_DIR / "Data" / "dataset.sqlite"
OUTPUT_TABLE = "dataset_pregame"
MAX_SNAPSHOT_AGE = timedelta(days=7)


def normalize_date(value):
    return datetime.fromisoformat(str(value)).date().isoformat()


def snapshot_dates(con):
    dates = []
    for table in table_names(con):
        try:
            if date.fromisoformat(table).isoformat() == table:
                dates.append(table)
        except ValueError:
            continue
    return sorted(dates)


def prior_snapshot(dates, game_day, season_start):
    """Daily stats include that day's results. Never admit same-day or prior-season data."""
    index = bisect_left(dates, game_day) - 1
    if index < 0 or dates[index] < season_start:
        return None
    if date.fromisoformat(game_day) - date.fromisoformat(dates[index]) > MAX_SNAPSHOT_AGE:
        return None
    return dates[index]


def fetch_team_table(con, snapshot_day):
    frame = read_table(con, snapshot_day)
    if not {"TEAM_NAME", "TEAM_ID", "Date"}.issubset(frame):
        raise ValueError(f"Snapshot {snapshot_day} missing team identity or date")
    if not frame.Date.eq(snapshot_day).all():
        raise ValueError(f"Snapshot dates disagree with table {snapshot_day}")
    names = frame.TEAM_NAME.map(canonical_team)
    if names.duplicated().any() or frame.TEAM_ID.duplicated().any():
        raise ValueError(f"Ambiguous team identity in snapshot {snapshot_day}")
    frame = frame.drop(columns=["TEAM_ID", "Date", "index"], errors="ignore")
    return frame.set_index(names).to_dict("index")


def build_game_features(teams, home_team, away_team):
    home, away = canonical_team(home_team), canonical_team(away_team)
    if home == away or home not in teams or away not in teams:
        return None
    return {**teams[home], **{f"{key}.1": value for key, value in teams[away].items()}}


def verified_board(rows, day, evidence):
    """Apply the historical snapshot selection and reconciliation to a v2 slate."""
    from src.Players.identity import team_name

    _, _, start, _ = season_on(toml.load(CONFIG_PATH)["get-data"], day)
    if start is None:
        raise ValueError(f"No configured season for {day}")
    with closing(sqlite3.connect(evidence.team_db.as_uri() + "?mode=ro", uri=True)) as db:
        snapshot = prior_snapshot(snapshot_dates(db), day.isoformat(), start.isoformat())
        if snapshot is None:
            raise ValueError(f"No recent prior team snapshot for {day}")
        teams = fetch_team_table(db, snapshot)
    records = []
    for row in rows:
        home, away = team_name(row["home"]), team_name(row["away"])
        stats = build_game_features(teams, home, away)
        if stats is None:
            raise ValueError(f"Missing prior statistics for {away} at {home}")
        records.append(dict(stats, Home=home, Away=away, Date=day.isoformat(),
                            SnapshotDate=snapshot, fair=row["fair"], OU=row.get("total")))
    frame = pd.DataFrame(records).drop(columns=["TEAM_NAME", "TEAM_NAME.1"])
    ready, audit = evidence.prepare(frame, labels=False)
    if len(ready) != len(frame):
        raise ValueError(f"Unverified pregame evidence: {audit.status.value_counts().to_dict()}")
    return ready


def season_games(odds_con, teams_con, dates, season_key, config):
    odds_table = select_odds_table(odds_con, season_key)
    if not odds_table:
        print(f"{season_key}: no odds table")
        return
    odds = read_table(odds_con, odds_table)
    issues = validate_games(odds, odds_table)
    if any("row" not in issue for issue in issues):
        raise ValueError(f"{odds_table}: {issues[0]['detail']}")
    invalid = {issue["row"] for issue in issues}
    skipped = Counter(invalid_odds=len(invalid))
    odds = odds.drop(index=list(invalid))
    odds["Date"] = odds.Date.map(normalize_date)
    season_start, season_end = season_bounds(config)
    start, end = season_start.isoformat(), season_end.isoformat()

    available = set(dates)
    for game_day, games in odds.groupby("Date", sort=True):
        if not start <= game_day <= end:
            skipped["outside_season"] += len(games)
            continue
        snapshot_day = prior_snapshot(dates, game_day, start)
        if snapshot_day is None:
            skipped["no_recent_prior_snapshot"] += len(games)
            continue
        teams = fetch_team_table(teams_con, snapshot_day)
        seen = recent_games(teams_con, date.fromisoformat(game_day), available, season_start)
        for row in games.itertuples(index=False):
            features = build_game_features(teams, row.Home, row.Away)
            if features is None:
                skipped["team_unavailable"] += 1
                continue
            points, line = float(row.Points), float(row.OU)
            yield {
                **features, "Date": game_day, "Date.1": game_day, "SnapshotDate": snapshot_day,
                "Score": points, "Home-Team-Win": int(float(row.Win_Margin) > 0),
                "OU": line, "OU-Cover": 2 if points == line else int(points > line),
                "Days-Rest-Home": min(row.Days_Rest_Home, seen.get(canonical_team(row.Home), 7)),
                "Days-Rest-Away": min(row.Days_Rest_Away, seen.get(canonical_team(row.Away), 7)),
            }
    print(f"{season_key}: skipped {dict(skipped)}")


def main():
    config = toml.load(CONFIG_PATH)
    with closing(sqlite3.connect(ODDS_DB_PATH.as_uri() + "?mode=ro", uri=True)) as odds_con, \
         closing(sqlite3.connect(TEAMS_DB_PATH.as_uri() + "?mode=ro", uri=True)) as teams_con:
        dates = snapshot_dates(teams_con)
        rows = [row for key, season in config["create-games"].items()
                for row in season_games(odds_con, teams_con, dates, key, season)]
    if not rows:
        raise ValueError("No usable pregame rows. Check odds and team snapshots.")
    frame = pd.DataFrame(rows).sort_values("Date", kind="stable")
    metadata = {"TEAM_NAME", "TEAM_NAME.1", "Date", "Date.1", "SnapshotDate"}
    numeric = frame.columns.difference(metadata)
    frame[numeric] = frame[numeric].astype(float)
    if not np.isfinite(frame[numeric].to_numpy()).all():
        raise ValueError("Non-finite inputs or inconsistent snapshot schema")
    with closing(sqlite3.connect(OUTPUT_DB_PATH)) as con:
        # Populate staging first. Swap only after a successful insert.
        frame.to_sql("_pregame_staging", con, if_exists="replace", index=False)
        with con:
            con.execute("BEGIN IMMEDIATE")
            con.execute(f'DROP TABLE IF EXISTS "{OUTPUT_TABLE}"')
            con.execute(f'ALTER TABLE "_pregame_staging" RENAME TO "{OUTPUT_TABLE}"')
    print(f"Wrote {len(frame)} games to {OUTPUT_TABLE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--injuries", action="store_true", help="Join official reports to existing pregame games")
    if parser.parse_args().injuries:
        from src.forecast.injuries import create_dataset
        create_dataset()
    else:
        main()
