"""Shared pregame inference for the command line and the Flask board."""
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
import sqlite3
import sys

import pandas as pd

from src.DataProviders.SbrOddsProvider import scoreboard
from src.Utils.Data_Validation import canonical_team, select_odds_table, quote_identifier
from src.Utils.Dictionaries import team_index_current
from src.Utils.Expected_Value import no_vig
from src.Utils.rest import recent_games
from src.markets.normalize import event_status, forecast_prices
from . import BUNDLE, EASTERN, ODDS, ROOT
from .features import build
from .model import predict
from .train import signal

builder = import_module("src.Process-Data.Create_Games")
stats = import_module("src.Process-Data.Get_Data")


def schedule(day, year):
    path = ROOT / "Data" / f"nba-{year}-UTC.csv"
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    tips = pd.to_datetime(frame.Date, format="%d/%m/%Y %H:%M", utc=True)
    return [(canonical_team(home), canonical_team(away), tip.to_pydatetime())
            for home, away, tip in zip(frame["Home Team"], frame["Away Team"], tips)
            if tip.tz_convert(EASTERN).date() == day]


def season_for(day):
    config = stats.load_config()
    key, season, _, _ = stats.select_current_season(config, day)
    if not key:
        raise ValueError(f"No configured NBA season for {day}")
    return config, key, season


def _prompt(label):
    print(label, file=sys.stderr, end="", flush=True)
    return input()


def board(books, now):
    day = now.astimezone(EASTERN).date()
    _, _, season = season_for(day)
    scheduled = schedule(day, season["start_year"])
    if books == ["manual"]:
        games = []
        for home, away, tip in scheduled:
            if tip > datetime.now(timezone.utc) and home in team_index_current and away in team_index_current:
                games.append(dict(home_team=home, away_team=away, date=tip.isoformat(), status="scheduled",
                                  home_ml={"manual": _prompt(f"{home} moneyline: ")},
                                  away_ml={"manual": _prompt(f"{away} moneyline: ")},
                                  total={"manual": _prompt("Total (blank if unavailable): ")}))
    else:
        games = scoreboard(day)
    observed = datetime.now(timezone.utc)
    if observed.astimezone(EASTERN).date() != day:
        raise RuntimeError("Slate date changed during refresh. Retry.")
    return quotes(games, books, observed, scheduled)


def quotes(games, books, now, scheduled):
    result = {book: [] for book in books}
    seen = set()
    for game in games:
        try:
            tip = datetime.fromisoformat(game["date"])
            home, away = (canonical_team(game[k]) for k in ("home_team", "away_team"))
        except (ValueError, KeyError, TypeError):
            continue
        if (tip.tzinfo is None or tip <= now or tip.astimezone(EASTERN).date() != now.astimezone(EASTERN).date()
                or home == away or home not in team_index_current or away not in team_index_current
                or event_status(game)[0] != "scheduled"):
            continue
        if (home, away) in seen:
            raise ValueError("Conflicting sportsbook games")
        seen.add((home, away))
        prices = forecast_prices(game, now, tip, include_spread=True)
        for book in books:
            key = book.strip().lower()
            if key not in prices:
                continue
            hp, ap, line, handicap = prices[key]
            result[book].append(dict(home=home, away=away, home_odds=hp, away_odds=ap,
                                     fair=no_vig(hp, ap), total=line, home_handicap=handicap,
                                     tip=tip.isoformat(), observed=now.isoformat(), book=book))
    if seen or any(tip > now for _, _, tip in scheduled):
        # The provider also returns [] on network errors. Never report an
        # unpriced scheduled slate as a verified day off.
        result = {book: rows for book, rows in result.items() if rows}
        if not result:
            raise RuntimeError("No usable pregame prices. Try another book or manual input.")
    elif not games and not scheduled:
        raise RuntimeError("No scoreboard returned. Unable to verify the slate.")
    return result


def prior_teams(day):
    config, season_key, season = season_for(day)
    yesterday = day - timedelta(days=1)
    if yesterday < datetime.strptime(season["start_date"], "%Y-%m-%d").date():
        raise ValueError("No prior team snapshot this season")
    with sqlite3.connect(stats.DB_PATH.as_uri() + "?mode=ro", uri=True) as con:
        if yesterday.isoformat() in builder.snapshot_dates(con):
            return builder.fetch_team_table(con, yesterday.isoformat())
    frame = stats.fetch_data(config["data_url"], yesterday, season["start_year"], season_key)
    if frame.empty:
        raise RuntimeError(f"No NBA snapshot for {yesterday}. Run Get_Data.")
    return frame.set_index(frame.TEAM_NAME.map(canonical_team)).to_dict("index")


def rest_days(day, teams):
    """Reconstruct recent games from prior NBA GP increments and recorded finals."""
    _, key, season = season_for(day)
    start = datetime.strptime(season["start_date"], "%Y-%m-%d").date()
    last = {}
    with sqlite3.connect(ODDS.as_uri() + "?mode=ro", uri=True) as con:
        table = select_odds_table(con, key)
        if table:
            query = f"SELECT Date, Home, Away FROM {quote_identifier(table)} " \
                    "WHERE Date < ? AND Points >= 120 AND Win_Margin != 0 ORDER BY Date"
            for when, home, away in con.execute(query, (day.isoformat(),)):
                last[canonical_team(home)] = last[canonical_team(away)] = datetime.fromisoformat(when).date()
    with sqlite3.connect(stats.DB_PATH.as_uri() + "?mode=ro", uri=True) as con:
        dates = set(builder.snapshot_dates(con))
        recent = recent_games(con, day, dates, start)
    return {name: min(recent.get(name, 7), (day - last[name]).days if name in last else 7)
            for name in teams}


def match_frame(rows, day, *, v2=None):
    if v2 is not None:
        return builder.verified_board(rows, day, v2)
    teams = prior_teams(day)
    rest = rest_days(day, teams)
    data = []
    for row in rows:
        home, away = row["home"], row["away"]
        stats_row = builder.build_game_features(teams, home, away)
        if not stats_row:
            raise ValueError(f"No prior statistics for {away} at {home}")
        stats_row["Days-Rest-Home"] = rest[home]
        stats_row["Days-Rest-Away"] = rest[away]
        stats_row["fair"] = row["fair"]
        stats_row["OU"] = row["total"]
        data.append(stats_row)
    return pd.DataFrame(data)


def forecast(rows, day, bundle, *, injuries=False, families=(), v2=None):
    if (bundle["version"] != (2 if v2 is not None else 1) or bundle["through"] >= day.isoformat()
            or bundle["moneyline"]["name"] not in ("calibration", "moneyline")
            or bundle["totals"]["name"] not in ("intercept", "total")):
        raise ValueError("Incompatible forecast or training cutoff")
    if v2 is not None:
        if injuries or families:
            raise ValueError("Cannot apply v1 auxiliary models to v2 features")
        if v2.observed is None or v2.observed.utcoffset() is None:
            raise ValueError("A v2 forecast needs a receipt-timed calendar")
        for row in rows:
            receipt = datetime.fromisoformat(row.get("observed", ""))
            tip = datetime.fromisoformat(row.get("tip", ""))
            if (receipt.utcoffset() is None or tip.utcoffset() is None
                    or receipt != v2.observed or receipt >= tip or tip.astimezone(EASTERN).date() != day
                    or row["fair"] != no_vig(row["home_odds"], row["away_odds"])):
                raise ValueError("Inconsistent v2 price, tip or receipt cutoff")
    frame = match_frame(rows, day, v2=v2)
    # Moneyline does not consume the total. Build totals only for posted lines.
    valid = frame.OU.notna()
    x = build(frame, totals=None)
    ml = predict(x, bundle["moneyline"])
    totals = dict(zip(frame.index[valid], predict(x[valid], bundle["totals"]))) if valid.any() else {}
    output = [dict(row, home_probability=float(p), over_probability=totals.get(i),
                 model=f"v{bundle['version']}-" + bundle["data_sha256"][:12], decision="PASS",
                 paper_side=signal(p, row["home_odds"], row["away_odds"]))
            for i, (row, p) in enumerate(zip(rows, ml, strict=True))]
    if injuries or families:
        from .injuries import apply
        return apply(output, frame, day, families=families, base=x)
    return output


def predict_all(books, *, injuries=False, families=()):
    now = datetime.now(timezone.utc)
    result = board(books, now)
    all_rows = [row for rows in result.values() for row in rows]
    if not all_rows:
        return result
    output = forecast(all_rows, now.astimezone(EASTERN).date(), json.loads(BUNDLE.read_text()),
                      injuries=injuries, families=families)
    ready = datetime.now(timezone.utc)
    if any((ready - datetime.fromisoformat(row["observed"])).total_seconds() > 120 for row in output):
        raise RuntimeError("Refresh took too long. Retry for current prices.")
    return {book: [row for row in output if row["book"] == book and datetime.fromisoformat(row["tip"]) > ready]
            for book in result}


def predict_today(sportsbook, *, injuries=False, families=()):
    return predict_all([sportsbook], injuries=injuries, families=families)[sportsbook]
