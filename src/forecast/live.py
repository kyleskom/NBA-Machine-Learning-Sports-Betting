"""Shared pregame inference for the command line and the Flask board."""
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
import sqlite3
import sys

import pandas as pd

from src.DataProviders import CoversOddsProvider, EspnOddsProvider
from src.DataProviders.SbrOddsProvider import scoreboard
from src.Utils.Data_Validation import canonical_team, select_odds_table, quote_identifier, valid_result
from src.Utils.Dictionaries import team_index_current
from src.Utils.Expected_Value import no_vig
from src.Utils.rest import recent_games
from src.markets.normalize import event_status, forecast_prices, fresh_price, provider_time, stamp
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


def _received(day):
    observed = datetime.now(timezone.utc)
    if observed.astimezone(EASTERN).date() != day:
        raise RuntimeError("Slate date changed during refresh. Retry.")
    return observed


def _automatic_board(books, day, scheduled, recording):
    # One whole source per book, with a separate receipt clock for each board.
    result = {}
    errors = []
    remaining = books
    providers = (("ESPN", EspnOddsProvider, (EspnOddsProvider.BOOK,)),
                 ("Covers", CoversOddsProvider, CoversOddsProvider.BOOKS))
    for name, provider, supported in providers:
        requested = [book for book in remaining if book.strip().lower() in supported]
        if recording or not requested:
            continue
        try:
            games = provider.scoreboard(day, scheduled)
            # Fall back on a failed request, never to override missing or
            # suspended prices on a successfully retrieved board.
            remaining = [book for book in remaining if book not in requested]
            result.update(quotes(games, requested, _received(day), scheduled))
        except (ValueError, RuntimeError, OSError) as exc:
            errors.append(f"{name}: {exc}")
    if remaining:
        try:
            result.update(quotes(scoreboard(day), remaining, _received(day), scheduled))
        except (ValueError, RuntimeError, OSError) as exc:
            errors.append(f"SBR: {exc}")
    if not result:
        raise RuntimeError(" ".join(errors) or "No usable pregame prices.")
    return result


def board(books, now, *, recording=False):
    day = now.astimezone(EASTERN).date()
    _, _, season = season_for(day)
    scheduled = schedule(day, season["start_year"])
    if books != ["manual"]:
        return _automatic_board(books, day, scheduled, recording)
    games = []
    for home, away, tip in scheduled:
        if tip > datetime.now(timezone.utc) and home in team_index_current and away in team_index_current:
            home_price = _prompt(f"{home} moneyline: ")
            games.append(dict(home_team=home, away_team=away, date=tip.isoformat(), status="scheduled",
                              entered_at=datetime.now(timezone.utc), home_ml={"manual": home_price},
                              away_ml={"manual": _prompt(f"{away} moneyline: ")},
                              total={"manual": _prompt("Total (blank if unavailable): ")}))
    return quotes(games, books, _received(day), scheduled)


def quotes(games, books, now, scheduled):
    result = {book: [] for book in books}
    fixtures = set(scheduled)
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
        if fixtures and (home, away, tip) not in fixtures:
            continue
        if home in seen or away in seen:
            raise ValueError("Conflicting sportsbook games")
        seen.update((home, away))
        prices = forecast_prices(game, now, tip, include_spread=True)
        for book in books:
            key = book.strip().lower()
            if key not in prices:
                continue
            hp, ap, line, handicap = prices[key]
            provider = provider_time(game, key)
            observed = game.get("entered_at", now) if key == "manual" else now
            if key == "manual" and (now - observed).total_seconds() > 120:
                print(f"Skipped expired manual prices for {away} at {home}.", file=sys.stderr)
                continue
            result[book].append(dict(home=home, away=away, home_odds=hp, away_odds=ap,
                                     source="manual" if key == "manual" else game.get("source", "sbrscrape"),
                                     event_id=game.get("game_id"),
                                     fair=no_vig(hp, ap), total=line, home_handicap=handicap,
                                     provider_time=stamp(provider) if provider is not None else None,
                                     tip=tip.isoformat(), observed=observed.isoformat(), book=book))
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
            query = f"SELECT Date, Home, Away, Points, Win_Margin FROM {quote_identifier(table)} " \
                    "WHERE Date < ? AND Points BETWEEN 120 AND 400 AND Win_Margin != 0 ORDER BY Date"
            for when, home, away, points, margin in con.execute(query, (day.isoformat(),)):
                if valid_result(points, margin):
                    last[canonical_team(home)] = last[canonical_team(away)] = datetime.fromisoformat(when).date()
    with sqlite3.connect(stats.DB_PATH.as_uri() + "?mode=ro", uri=True) as con:
        dates = set(builder.snapshot_dates(con))
        recent = recent_games(con, day, dates, start,
                              yesterday_gp={name: row["GP"] for name, row in teams.items()})
    return {name: min(recent.get(name, 7), (day - last[name]).days if name in last else 7)
            for name in teams}


def match_frame(rows, day, *, v2=None):
    if v2 is not None:
        return builder.verified_board(rows, day, v2)
    teams = prior_teams(day)
    required = {"GP", "FGA", "FTA", "OREB", "TOV", "PLUS_MINUS", "W_PCT", "FGM", "FG3M", "MIN", "FG3A", "PTS"}
    if any(not required.issubset(stats_row) for stats_row in teams.values()):
        raise ValueError("Incomplete prior team statistics")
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


def predict_all(books, *, injuries=False, families=(), recording=False):
    now = datetime.now(timezone.utc)
    result = board(books, now, recording=recording)
    all_rows = [row for rows in result.values() for row in rows]
    if not all_rows:
        return result
    output = forecast(all_rows, now.astimezone(EASTERN).date(), json.loads(BUNDLE.read_text()),
                      injuries=injuries, families=families)
    ready = _received(now.astimezone(EASTERN).date())
    # Separate boards can expire at different times during inference. Keep
    # a fresh book available and flag an expired one as missing on the board.
    current = [row for row in output if fresh_price(row, ready)]
    if not current:
        raise RuntimeError("Refresh took too long. Retry for current prices.")
    return {book: [row for row in current if row["book"] == book and datetime.fromisoformat(row["tip"]) > ready]
            for book in result if not result[book] or any(row["book"] == book for row in current)}


def predict_today(sportsbook, *, injuries=False, families=(), recording=False):
    return predict_all([sportsbook], injuries=injuries, families=families, recording=recording)[sportsbook]
