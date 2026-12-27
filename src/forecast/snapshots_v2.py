"""Read-only reconciliation of dated team aggregates against regular-season finals.

SnapshotDate identifies the source table. It is not a fetch timestamp. These
checks establish which games the values agree with, not when they were seen.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from datetime import date
from functools import lru_cache
from math import isclose, isfinite
from pathlib import Path
import sqlite3

import pandas as pd
import toml

from src.DataProviders.seasons import season_bounds
from src.Players.identity import team_id
from src.Utils.Data_Validation import quote_identifier, table_names
from . import ROOT


MAX_AGE_DAYS = 7
# Aggregate inputs used by features.build plus the win/loss reconciliation.
STATS = {"GP", "W", "L", "W_PCT", "PTS", "PLUS_MINUS", "MIN", "FGM", "FGA",
         "FG3M", "FG3A", "FTA", "OREB", "TOV"}
METADATA = {"TEAM_NAME", "TEAM_ID", "Date", "index"}


def _day(value):
    try:
        parsed = date.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.isoformat() == str(value) else None


def _read_snapshot(con, day):
    """Index only unambiguous team IDs. Early tables can omit idle franchises."""
    cursor = con.execute(f"SELECT * FROM {quote_identifier(day)}")
    columns = {col[0] for col in cursor.description}
    if not (STATS | {"TEAM_ID", "TEAM_NAME", "Date"}) <= columns:
        return {}, (), "incomplete_snapshot"
    teams = {}
    for record in cursor:
        try:
            identity = team_id(record["TEAM_ID"])
            named = team_id(record["TEAM_NAME"])
        except ValueError:
            return {}, (), "unknown_snapshot_team"
        if identity != named:
            teams[identity] = teams[named] = None
        elif identity in teams:
            teams[identity] = None
        else:
            teams[identity] = dict(record)
    return teams, columns - METADATA, None


def _verify_side(out, row, suffix, identity, source, columns, games, day, snapshot):
    """Match the exact observed GP prefix. Never move a snapshot to another date."""
    dates, appearances = games
    expected = bisect_left(dates, day)
    through_snapshot = bisect_right(dates, snapshot)
    out["expected_gp"] = expected
    if identity not in source:
        return "missing_snapshot_team"
    team = source[identity]
    if team is None:
        return "ambiguous_snapshot_team"
    if team["Date"] != snapshot:
        return "snapshot_date_mismatch"
    try:
        observed = float(team["GP"])
        if not observed.is_integer() or observed <= 0:
            return "invalid_gp"
        gp = int(observed)
        out.update(observed_gp=gp, gp_lag=expected - gp)
        # Cross-check every archived field represented in the feature row, not
        # only GP. Subsets must still include all required model inputs.
        for key in columns:
            field = key + suffix
            if field not in row and key not in STATS:
                continue
            value = float(team[key])
            if not isfinite(value) or value != float(row[field]):
                return "snapshot_feature_mismatch"
    except (TypeError, ValueError, KeyError, OverflowError):
        return "invalid_snapshot_feature"
    if gp > through_snapshot:
        return "gp_ahead_of_calendar"
    # Some source tables exclude all games on their own date. This is only
    # credible when the missing appearance was that day and the prior totals fit.
    excluded_day = gp < through_snapshot
    if excluded_day and (gp != through_snapshot - 1 or dates[gp] != snapshot):
        return "unexplained_gp_lag"
    included = appearances[:gp]
    wins = sum(g.points > g.opponent_points for g in included)
    points = sum(g.points for g in included)
    margin = points - sum(g.opponent_points for g in included)
    # NBA tables report per-game points and margin to one decimal, W_PCT to three.
    for key, expected_value, tolerance in (
        ("W", wins, 0), ("L", gp - wins, 0), ("W_PCT", wins / gp, 0.00050001),
        ("PTS", points / gp, 0.05000001), ("PLUS_MINUS", margin / gp, 0.05000001),
    ):
        if not isclose(float(team[key]), expected_value, rel_tol=0, abs_tol=tolerance):
            out["mismatch"] = f"{key} {team[key]} vs {expected_value:.6g} from verified games"
            return "aggregate_mismatch"
    causes = []
    if excluded_day:
        causes.append("snapshot_day_excluded")
    if through_snapshot < expected:
        causes.append("games_after_snapshot")
    out.update(last_game_date=included[-1].day, last_game_id=included[-1].game_id,
               lag_reason="+".join(causes) or "none")
    return "verified"


def audit(rows, calendar, team_db=ROOT / "Data/TeamData.sqlite"):
    """Return one diagnostic row per matchup in the original order and index.

    Use only rows whose snapshot_status is 'verified'. Each team's expected_gp
    counts regular-season games strictly before Date, including verified neutral
    appearances. Postseason games affect rest separately and never increment GP.
    """
    if rows.empty or not rows.columns.is_unique:
        raise ValueError("Expected nonempty pregame rows with unique columns")
    seasons = [(key, *season_bounds(fields)) for key, fields in
               toml.load(ROOT / "config.toml")["get-data"].items()]

    @lru_cache(maxsize=None)
    def history(identity, season):
        games = calendar.appearances(identity, season, season_type="Regular Season")
        return tuple(game.day for game in games), games

    by_date = defaultdict(list)
    for position, key in enumerate(rows.SnapshotDate):
        by_date[str(key)].append(position)
    result = [None] * len(rows)
    with closing(sqlite3.connect(Path(team_db).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.execute("BEGIN")
        con.row_factory = sqlite3.Row
        tables = set(table_names(con))
        for key, positions in by_date.items():
            snapshot = _day(key)
            source = None
            for position in positions:
                row = rows.iloc[position].to_dict()
                day = _day(row["Date"])
                age = (day - snapshot).days if day and snapshot else None
                record = {"snapshot_date": key, "snapshot_age_days": age}
                result[position] = record
                season = next(((name, start) for name, start, end in seasons
                               if day and start <= day <= end), None)
                issue = None
                if age is None:
                    issue = "invalid_date"
                elif age <= 0:
                    issue = "same_or_future_snapshot"
                elif age > MAX_AGE_DAYS:
                    issue = "stale_snapshot"
                elif not season or snapshot < season[1]:
                    issue = "out_of_season"
                elif key not in tables:
                    issue = "missing_snapshot"
                else:
                    if source is None:
                        source = _read_snapshot(con, key)
                    issue = source[2]
                try:
                    home = team_id(row.get("Home", row.get("TEAM_NAME")))
                    away = team_id(row.get("Away", row.get("TEAM_NAME.1")))
                    if home == away:
                        issue = issue or "same_team"
                except ValueError:
                    home = away = None
                    issue = issue or "unknown_team"
                for side, suffix, identity in (("home", "", home), ("away", ".1", away)):
                    info = dict(expected_gp=None, observed_gp=None, gp_lag=None,
                                last_game_id=None, last_game_date=None, lag_reason=None, mismatch=None)
                    info["snapshot_status"] = issue or _verify_side(
                        info, row, suffix, identity, source[0], source[1],
                        history(identity, season[0]), day.isoformat(), key)
                    record.update({f"{side}_{k}": v for k, v in info.items()})
                record["snapshot_status"] = next(
                    (record[f"{side}_snapshot_status"] for side in ("home", "away")
                     if record[f"{side}_snapshot_status"] != "verified"), "verified")
    return pd.DataFrame(result, index=rows.index)
