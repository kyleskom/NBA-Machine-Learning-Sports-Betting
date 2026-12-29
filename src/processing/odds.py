"""Append sportsbook scores and prices to the season's odds table."""

import random
import re
import sqlite3
import time
from contextlib import closing
from datetime import date

import pandas as pd

from src.paths import DATA_DIR
from src.Utils.Dictionaries import canonical_team
from .common import (
    collection_parser, collection_window, identifier, iter_dates, load_config,
    parse_date_value, season_on, selected_seasons, table_exists,
)

DB_PATH = DATA_DIR / "OddsData.sqlite"
FINAL_STATUS = re.compile(r"final(?:[ /-]*\d*ot)?|completed|finished", re.IGNORECASE)


def fetch_scoreboard(date_pointer):
    from sbrscrape import Scoreboard

    try:
        return Scoreboard(date=date_pointer)
    except Exception as exc:
        print(f"Failed to fetch odds data for {date_pointer}: {exc}")
        return None


def select_current_season(config, today):
    return season_on(config["get-odds-data"], today)


def get_existing_dates(con, season_key):
    if not table_exists(con, season_key):
        return set()
    rows = con.execute(f"SELECT DISTINCT Date FROM {identifier(season_key)}")
    return {day for (value,) in rows if (day := parse_date_value(value))}


def get_existing_games_by_date(con, season_key, start_date, end_date):
    games = {}
    if table_exists(con, season_key):
        for value, home, away in con.execute(f"SELECT Date, Home, Away FROM {identifier(season_key)}"):
            day = parse_date_value(value)
            if day and start_date <= day <= end_date:
                games.setdefault(day, []).append((home, away))
    return games


def get_teams_last_played(con, season_key, before_date):
    by_day = get_existing_games_by_date(con, season_key, date.min, before_date)
    last_played = {}
    for day in sorted(by_day):
        if day < before_date:
            for home, away in by_day[day]:
                last_played[canonical_team(home)] = last_played[canonical_team(away)] = day
    return last_played


def append_game_rows(game_rows, date_pointer, game, sportsbook, teams_last_played):
    # Older feeds omit status. SBR may also supply a tip time, a live clock or
    # an in-progress score, none of which establishes the outcome of a game.
    status = str(game.get("status") or "").strip()
    if status and not FINAL_STATUS.fullmatch(status):
        return False

    def days_rest(team):
        previous = teams_last_played.get(canonical_team(team))
        return 7 if previous is None else (date_pointer - previous).days

    def price(market):
        value = (game.get(market) or {}).get(sportsbook)
        if value is None:
            raise KeyError(market)
        return value

    home, away = game["home_team"], game["away_team"]
    if game.get("home_score") is None or game.get("away_score") is None:
        raise KeyError("score")
    game_rows.append({
        "Date": date_pointer,
        "Home": home,
        "Away": away,
        "OU": price("total"),
        "Spread": price("away_spread"),
        "ML_Home": price("home_ml"),
        "ML_Away": price("away_ml"),
        "Points": game["away_score"] + game["home_score"],
        "Win_Margin": game["home_score"] - game["away_score"],
        "Days_Rest_Home": days_rest(home),
        "Days_Rest_Away": days_rest(away),
    })
    # Only stored rows can be replayed on the next update.
    teams_last_played[canonical_team(home)] = teams_last_played[canonical_team(away)] = date_pointer
    return True


def collect_odds_for_dates(dates, sportsbook, teams_last_played, existing=None, include_partial=False):
    rows = []
    for day in dates:
        stored = existing.get(day, ()) if existing is not None else ()
        seen = set()
        for home, away in stored:
            home, away = canonical_team(home), canonical_team(away)
            teams_last_played[home] = teams_last_played[away] = day
            seen.add((home, away))
        if stored and not include_partial:
            continue

        print("Backfilling odds data:" if existing is not None else "Getting odds data:", day)
        scoreboard = fetch_scoreboard(day)
        for game in getattr(scoreboard, "games", None) or ():
            try:
                key = canonical_team(game["home_team"]), canonical_team(game["away_team"])
                if key not in seen and append_game_rows(rows, day, game, sportsbook, teams_last_played):
                    seen.add(key)
            except KeyError as exc:
                print(f"Skipping {game.get('away_team')} at {game.get('home_team')}: "
                      f"missing {sportsbook} {exc}")
        time.sleep(random.randint(1, 3))
    return rows


def append_season(con, key, rows):
    if rows:
        pd.DataFrame(rows).to_sql(key, con, if_exists="append", index=False)


def backfill_season(con, season_key, value, sportsbook, today, include_partial=False):
    start, end = collection_window(value, today, backfill=True)
    existing = get_existing_games_by_date(con, season_key, start, end)
    rows = collect_odds_for_dates(iter_dates(start, end), sportsbook, {}, existing, include_partial)
    append_season(con, season_key, rows)


def main(sportsbook="fanduel", backfill=False, season=None, today=None, db_path=DB_PATH,
         include_partial=False, config=None):
    if config is None:
        config = load_config()
    today = today or date.today()
    with closing(sqlite3.connect(db_path)) as con:
        for key, settings in selected_seasons(config["get-odds-data"], today, backfill, season):
            if backfill:
                backfill_season(con, key, settings, sportsbook, today, include_partial)
                continue

            existing = get_existing_dates(con, key)
            start, end = collection_window(settings, today, False, existing)
            if start > end:
                print("No new odds dates to fetch. Latest date:", max(existing, default=None))
                continue
            last_played = get_teams_last_played(con, key, start)
            rows = collect_odds_for_dates(iter_dates(start, end), sportsbook, last_played)
            append_season(con, key, rows)


def cli():
    parser = collection_parser(__doc__)
    parser.add_argument("--sportsbook", default="fanduel", help="Sportsbook key (default: fanduel).")
    parser.add_argument("--include-partial", action="store_true",
                        help="Recheck existing dates during backfill and append missing matchups.")
    args = parser.parse_args()
    if args.include_partial and not args.backfill:
        parser.error("--include-partial requires --backfill")
    main(**vars(args))
