"""Compare odds sources by matchup while preserving legacy table precedence."""

import math
from collections import Counter

import pandas as pd

from src.Utils.Dictionaries import canonical_team
from .common import identifier, parse_date_value, table_exists
from .legacy_dates import parse_legacy_date

GAME_FIELDS = ("OU", "Points", "Win_Margin", "Days_Rest_Home", "Days_Rest_Away")
# Review bounds for this archive, where the non-outlier totals span 134–351.
# Flag likely truncated or malformed scores rather than estimating a correction.
MIN_TOTAL, MAX_TOTAL = 120, 400


def odds_tables(con, season):
    candidates = (f"odds_{season}_new", f"odds_{season}", f"{season}_new", season)
    return [name for name in candidates if table_exists(con, name)]


def select_odds_table(con, season_key):
    return next(iter(odds_tables(con, season_key)), None)


def normalized_dates(values, season):
    """Compare converted and raw archives without rewriting either source."""
    seen_january = False
    for value in values:
        day = parse_date_value(value)
        if day is None:
            try:
                day, seen_january = parse_legacy_date(value, season.split("-")[0], seen_january)
            except ValueError:
                day = None
        yield day.isoformat() if day else None


def valid_game(row):
    line, points, margin, home_rest, away_rest = (row[field] for field in GAME_FIELDS)
    return (
        all(map(math.isfinite, (line, points, margin, home_rest, away_rest)))
        and float(points).is_integer() and float(margin).is_integer()
        and line > 0 and points > abs(margin) > 0 and (points + margin) % 2 == 0
        and min(home_rest, away_rest) > 0
    )


def reconcile(frames, season, report):
    """Select one row per agreed game. Never guess between conflicting results."""
    by_game = {}
    for source, frame in frames.items():
        if frame.empty:
            continue
        missing = {"Date", "Home", "Away", *GAME_FIELDS} - set(frame)
        if missing:
            raise ValueError(f"{source} missing columns: {', '.join(sorted(missing))}")
        frame = frame.copy()
        for field in GAME_FIELDS:
            frame[field] = pd.to_numeric(frame[field], errors="coerce")
        dates = normalized_dates(frame.Date, season)
        for row, day in zip(frame.to_dict("records"), dates):
            key = day, canonical_team(row["Home"]), canonical_team(row["Away"])
            by_game.setdefault(key, []).append((source, row))

    # Count distinct matchups once even when two books report the same game.
    appearances = Counter(
        (day, team) for day, home, away in by_game for team in (home, away)
    )
    accepted = []
    counts = Counter()
    preferred = next(iter(frames))
    for (day, home, away), candidates in by_game.items():
        source, row = candidates[0]
        differences = [
            field for field in GAME_FIELDS if any(
                other[field] != row[field] for _, other in candidates[1:]
            )
        ]
        if differences:
            status = "conflict"
        elif not day or not home or not away or home == away or not valid_game(row):
            status = "invalid"
        elif not MIN_TOTAL <= row["Points"] <= MAX_TOTAL:
            status = "suspect_total"
        elif appearances[day, home] > 1 or appearances[day, away] > 1:
            status = "ambiguous_team_day"
        else:
            status = "preferred" if source == preferred else "supplement"
            accepted.append({**row, "Date": day})
        counts[status] += 1
        if report is not None:
            report.append({
                "season": season, "date": day, "home": home, "away": away,
                "sources": ", ".join(name for name, _ in candidates),
                "legacy_source": preferred if source == preferred else "",
                "pregame_odds": status, "differences": ", ".join(differences),
            })
    print(f"{season} pregame odds: {dict(counts)}")
    return pd.DataFrame.from_records(accepted)


def season_odds(con, season, pregame=False, report=None):
    frames = {}
    for name in odds_tables(con, season):
        frames[name] = pd.read_sql_query(f"SELECT * FROM {identifier(name)}", con)
    if not frames:
        print(f"Missing odds tables for {season}.")
        return pd.DataFrame()

    preferred, legacy = next(iter(frames.items()))
    if len(frames) > 1:
        print(f"{season} odds: " + ", ".join(f"{name}={len(df)}" for name, df in frames.items())
              + f" (legacy uses {preferred})")
    if pregame or report is not None:
        resolved = reconcile(frames, season, report)
        if pregame:
            return resolved
    return legacy
