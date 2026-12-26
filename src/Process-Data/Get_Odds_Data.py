import argparse
import math
import os
import random
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import toml

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(1, os.fspath(BASE_DIR))

from src.DataProviders.SbrOddsProvider import scoreboard
from src.Utils.Data_Validation import canonical_team, quote_identifier, select_odds_table  # noqa: E402

EASTERN = ZoneInfo("America/New_York")
CONFIG_PATH = BASE_DIR / "config.toml"
DB_PATH = BASE_DIR / "Data" / "OddsData.sqlite"
MIN_DELAY_SECONDS = 1
MAX_DELAY_SECONDS = 3


def load_config():
    return toml.load(CONFIG_PATH)


def iter_dates(start_date, end_date):
    date_pointer = start_date
    while date_pointer <= end_date:
        yield date_pointer
        date_pointer += timedelta(days=1)


def fetch_scoreboard(date_pointer):
    try:
        return SimpleNamespace(games=scoreboard(date_pointer))
    except Exception as exc:
        print(f"Failed to fetch odds data for {date_pointer}: {exc}")
        return None


def parse_date_value(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(value, fmt).date()
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(value).date()
        except ValueError:
            return None
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value)).date()
    except ValueError:
        return None


def table_exists(con, table_name):
    cursor = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    return cursor.fetchone() is not None


def select_current_season(config, today):
    for season_key, value in config["get-odds-data"].items():
        start_date = datetime.strptime(value["start_date"], "%Y-%m-%d").date()
        end_date = datetime.strptime(value["end_date"], "%Y-%m-%d").date()
        if start_date <= today <= end_date:
            return season_key, value, start_date, end_date
    return None, None, None, None


def get_existing_dates(con, season_key):
    if not table_exists(con, season_key):
        return set()
    cursor = con.execute(f'SELECT DISTINCT Date FROM {quote_identifier(season_key)}')
    dates = set()
    for (value,) in cursor.fetchall():
        date_value = parse_date_value(value)
        if date_value:
            dates.add(date_value)
    return dates


def valid_result(points, margin):
    return (120 <= points <= 400 and 0 < abs(margin) < points
            and (points + margin) % 2 == 0 and (points - margin) % 2 == 0)


def optional_price(game, market, sportsbook):
    prices = game.get(market)
    if not isinstance(prices, dict):
        return None
    try:
        price = float(prices.get(sportsbook))
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and abs(price) >= 100 else None


def append_game_rows(game_rows, date_pointer, game, sportsbook, teams_last_played):
    """Accept only explicit finals for this Eastern game day and a complete book."""
    status = str(game.get("status", "")).strip().lower()
    if not re.fullmatch(r"final(?:[ /-]*[0-9]*ot)?|completed|finished", status):
        return
    tip = None
    if game.get("date"):
        tip = datetime.fromisoformat(game["date"])
        if tip.tzinfo is None or tip.astimezone(EASTERN).date() != date_pointer:
            return

    home, away = (canonical_team(game[key] or "") for key in ("home_team", "away_team"))
    if not home or not away or home == away:
        return
    scores = [float(game[key]) for key in ("home_score", "away_score")]
    if not all(score.is_integer() and score > 0 for score in scores):
        return
    points, margin = int(sum(scores)), int(scores[0] - scores[1])
    if not valid_result(points, margin):
        return

    total, spread, home_ml, away_ml = (
        float(game[key][sportsbook]) for key in ("total", "away_spread", "home_ml", "away_ml")
    )
    if not all(map(math.isfinite, (total, spread, home_ml, away_ml))):
        return
    if not 120 <= total <= 350 or not (2 * total).is_integer() or min(abs(home_ml), abs(away_ml)) < 100:
        return

    def days_rest(team):
        previous = teams_last_played.get(team)
        return (date_pointer - previous).days if previous else 7

    home_days, away_days = days_rest(home), days_rest(away)
    if min(home_days, away_days) < 1:
        return
    game_rows.append({
        "Date": date_pointer.isoformat(), "Home": home, "Away": away,
        "OU": total, "Spread": spread, "ML_Home": home_ml, "ML_Away": away_ml,
        "Points": points, "Win_Margin": margin,
        "Days_Rest_Home": home_days, "Days_Rest_Away": away_days,
        "Sportsbook": sportsbook, "TipUTC": tip.astimezone(timezone.utc).isoformat() if tip else None,
        "OverOdds": optional_price(game, "over_odds", sportsbook),
        "UnderOdds": optional_price(game, "under_odds", sportsbook),
    })
    teams_last_played[home] = teams_last_played[away] = date_pointer


def collect_odds_for_dates(dates, sportsbook, teams_last_played):
    rows = []
    empty = []
    for day in dates:
        print("Getting odds data:", day)
        sb = fetch_scoreboard(day)
        if not getattr(sb, "games", None):
            empty.append(day.isoformat())
        for game in getattr(sb, "games", []) or []:
            try:
                if isinstance(game, dict):
                    append_game_rows(rows, day, game, sportsbook, teams_last_played)
            except (KeyError, TypeError, ValueError) as exc:
                print(f"Skipped malformed or incomplete {sportsbook} game on {day}: {exc}")
        time.sleep(random.randint(MIN_DELAY_SECONDS, MAX_DELAY_SECONDS))
    if empty:
        print("No board returned (idle date or feed gap):", ", ".join(empty))
    return rows


def merge_finals(con, table, rows):
    """Reconcile by game, preserving earlier prices and games omitted by a partial response."""
    if not rows:
        print(f"No complete finals returned for {table}. No changes made.")
        return
    if not table_exists(con, table):
        pd.DataFrame(rows).head(0).to_sql(table, con, index=False)
    name = quote_identifier(table)
    columns = ", ".join(map(quote_identifier, rows[0]))
    parameters = ", ".join(f":{key}" for key in rows[0])
    with con:
        con.execute("BEGIN IMMEDIATE")
        present = {item[1] for item in con.execute(f"PRAGMA table_info({name})")}
        for column, kind in (("Sportsbook", "TEXT"), ("TipUTC", "TEXT"),
                             ("OverOdds", "REAL"), ("UnderOdds", "REAL")):
            if column not in present:
                con.execute(f'ALTER TABLE {name} ADD COLUMN "{column}" {kind}')
        existing = {}
        for rowid, day, home, away, points, margin in con.execute(
            f'SELECT rowid, Date, Home, Away, Points, Win_Margin FROM {name}'
        ):
            key = (parse_date_value(day), canonical_team(home), canonical_team(away))
            existing[key] = (rowid, points, margin)
        for row in rows:
            game = existing.get((parse_date_value(row["Date"]), row["Home"], row["Away"]))
            if game is None:
                con.execute(f"INSERT INTO {name} ({columns}) VALUES ({parameters})", row)
            elif (game[1], game[2]) != (row["Points"], row["Win_Margin"]):
                con.execute(f"UPDATE {name} SET Points=?, Win_Margin=? WHERE rowid=?",
                            (row["Points"], row["Win_Margin"], game[0]))

        # An inserted game can change rest for later games already in the table.
        last = {}
        updates = []
        for rowid, raw_day, home, away, points, margin in con.execute(
            f"SELECT rowid, Date, Home, Away, Points, Win_Margin FROM {name} ORDER BY Date"
        ):
            day = parse_date_value(raw_day)
            if not day or points is None or margin is None or not valid_result(points, margin):
                continue
            teams = (canonical_team(home), canonical_team(away))
            rest = [(day - last[team]).days if team in last else 7 for team in teams]
            if min(rest) < 1:
                raise ValueError(f"Conflicting games on {day} for {teams}")
            last[teams[0]] = last[teams[1]] = day
            updates.append((*rest, rowid))
        con.executemany(f"UPDATE {name} SET Days_Rest_Home=?, Days_Rest_Away=? WHERE rowid=?", updates)


def backfill_season(con, season_key, value, sportsbook, today, *, incremental=False):
    start = datetime.strptime(value["start_date"], "%Y-%m-%d").date()
    end = min(today, datetime.strptime(value["end_date"], "%Y-%m-%d").date())
    table = select_odds_table(con, season_key) or f"odds_{season_key}"
    if incremental:
        # Revisit the latest two days to fill partially available slates.
        existing = [d for d in get_existing_dates(con, table) if start <= d <= end]
        if existing:
            start = max(start, max(existing) - timedelta(days=1))
    if start <= end:
        rows = collect_odds_for_dates(iter_dates(start, end), sportsbook, {})
        merge_finals(con, table, rows)


def main(sportsbook="fanduel", backfill=False, season=None, today=None, db_path=DB_PATH):
    config = load_config()
    if today is None:
        today = datetime.now(EASTERN).date()
    seasons = config["get-odds-data"]
    if season and season not in seasons:
        raise ValueError(f"Unknown season {season}")
    if backfill:
        keys = [season] if season else seasons.keys()
    else:
        key = select_current_season(config, today)[0] or select_current_season(config, today - timedelta(days=1))[0]
        if not key:
            print("No completed game day in configured seasons:", today)
            return
        keys = [key]
    with sqlite3.connect(db_path) as con:
        for key in keys:
            backfill_season(con, key, seasons[key], sportsbook, today, incremental=not backfill)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NBA odds data from SBR.")
    parser.add_argument(
        "--sportsbook",
        default="fanduel",
        help="Sportsbook key to pull odds from (default: fanduel).",
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Revisit all past game dates in configured seasons to repair gaps and partial finals.",
    )
    parser.add_argument(
        "--season",
        help="Limit backfill to a single season key (e.g. 2025-26).",
    )
    args = parser.parse_args()
    main(sportsbook=args.sportsbook, backfill=args.backfill, season=args.season)
