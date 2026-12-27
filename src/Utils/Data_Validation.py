"""Offline screening of stored NBA data; never changes or repairs source rows."""

from collections import defaultdict
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def numerically_equal(left, right):
    return bool(np.isclose(number(left), number(right), rtol=0, atol=1e-8))


def quote_identifier(value):
    return '"' + value.replace('"', '""') + '"'


def read_table(connection, table):
    return pd.read_sql_query(f"SELECT * FROM {quote_identifier(table)}", connection)


def table_names(connection):
    return [row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )]


def sample_dates_by_year(values, dates_per_year=4):
    """Choose distinct dates spread across each calendar year's available games."""
    if dates_per_year < 2:
        raise ValueError("dates_per_year must be at least 2")
    dates = pd.to_datetime(pd.Series(list(values)), format="mixed", errors="coerce")
    by_year = defaultdict(set)
    for value in dates.dropna():
        by_year[value.year].add(value.date().isoformat())
    result = {}
    for year, values in sorted(by_year.items()):
        ordered = sorted(values)
        indices = np.linspace(0, len(ordered) - 1, min(dates_per_year, len(ordered)), dtype=int)
        result[str(year)] = [ordered[i] for i in indices]
    return result


TEAM_ALIASES = {
    "Los Angeles Clippers": "LA Clippers",
    "Charlotte Bobcats": "Charlotte Hornets",
    "New Orleans Hornets": "New Orleans Pelicans",
}


def canonical_team(value):
    name = str(value).strip()
    return TEAM_ALIASES.get(name, name)


def valid_result(points, margin):
    """An NBA final must imply two positive integer scores and a winner."""
    points, margin = number(points), number(margin)
    return (120 <= points <= 400 and 0 < abs(margin) < points
            and points.is_integer() and margin.is_integer() and (points + margin) % 2 == 0)


def validate_games(frame, source, dataset=False):
    """Check all rows, including rows outside the date sample.

    Score/line limits are broad review thresholds, not proof of a correct result.
    """
    issues = []
    home, away, score = ("TEAM_NAME", "TEAM_NAME.1", "Score") if dataset else ("Home", "Away", "Points")
    required = ["Date", home, away, score, "OU"]
    required += ["Home-Team-Win", "OU-Cover", "Days-Rest-Home", "Days-Rest-Away"] if dataset else ["Win_Margin", "Days_Rest_Home", "Days_Rest_Away"]

    def add(code, mask, detail):
        for position in np.flatnonzero(np.asarray(mask)):
            row = frame.iloc[position]
            issues.append({"source": source, "row": int(position), "date": str(row.get("Date", "")),
                           "home": str(row.get(home, "")), "away": str(row.get(away, "")),
                           "code": code, "detail": detail})

    missing = sorted(set(required) - set(frame.columns))
    if missing:
        return [{"source": source, "code": "missing_columns", "detail": ", ".join(missing)}]
    if frame.empty:
        return [{"source": source, "code": "empty_table", "detail": "No game rows"}]
    add("invalid_date", pd.to_datetime(frame.Date, format="mixed", errors="coerce").isna(), "Date cannot be parsed")
    for col in [home, away]:
        add("invalid_team", frame[col].isna() | frame[col].astype(str).str.strip().eq(""), f"{col} is missing")
    teams = frame[[home, away]].apply(lambda col: col.map(canonical_team))
    add("same_team", teams[home].eq(teams[away]), "Home and away teams must differ")
    keys = teams.copy()
    keys["Date"] = pd.to_datetime(frame.Date, format="mixed", errors="coerce").dt.strftime("%Y-%m-%d")
    add("duplicate_game", keys.duplicated(keep=False), "Repeated date/home/away key")
    # Every non-metadata column in a training table should be finite numeric data.
    metadata = {home, away, "Date", "Date.1", "SnapshotDate", "index", "index.1"}
    numeric = [c for c in frame if c not in metadata] if dataset else [score, "OU", "Win_Margin", "Days_Rest_Home", "Days_Rest_Away"]
    numbers = {}
    for col in numeric:
        numbers[col] = pd.to_numeric(frame[col], errors="coerce")
        add("nonfinite_numeric", ~np.isfinite(numbers[col]), f"{col} is missing, nonnumeric, or infinite")
    scores, lines = numbers[score], numbers["OU"]
    add("suspect_score", ~scores.between(120, 400) | scores.mod(1).ne(0), "Combined final score must be an integer in review range [120, 400]")
    add("suspect_total", ~lines.between(120, 350) | (lines * 2).mod(1).ne(0), "Total must be a half-point increment in review range [120, 350]")
    for col in required:
        if "Rest" in col:
            add("invalid_rest", numbers[col].lt(1) | numbers[col].mod(1).ne(0), f"{col} must be a positive integer")
    if dataset:
        if "SnapshotDate" in frame:
            snapshot = pd.to_datetime(frame.SnapshotDate, format="%Y-%m-%d", errors="coerce")
            game = pd.to_datetime(frame.Date, format="mixed", errors="coerce")
            add("invalid_snapshot_date", ~snapshot.lt(game.dt.normalize()), "Snapshot must precede game day")
        expected = np.where(scores < lines, 0, np.where(scores > lines, 1, 2))
        add("incorrect_ou_label", numbers["OU-Cover"].ne(expected), "OU-Cover must be 0=UNDER, 1=OVER, 2=PUSH")
        add("invalid_winner", ~numbers["Home-Team-Win"].isin([0, 1]), "Home-Team-Win must be 0 or 1")
        if "Date.1" in frame:
            add("mismatched_team_dates", pd.to_datetime(frame.Date, format="mixed", errors="coerce").ne(pd.to_datetime(frame["Date.1"], format="mixed", errors="coerce")), "Home and away snapshot dates differ")
    else:
        margin = numbers["Win_Margin"]
        add("invalid_margin", margin.eq(0) | margin.mod(1).ne(0) | margin.abs().ge(scores) | (scores + margin).mod(2).ne(0), "Margin must imply two positive integer scores and a winner")
    return issues


def validate_team_snapshot(frame, source):
    issues = []
    required = {"TEAM_ID", "TEAM_NAME", "GP", "W", "L", "W_PCT", "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB"}
    missing = sorted(required - set(frame.columns))
    if missing:
        return [{"source": source, "code": "missing_columns", "detail": ", ".join(missing)}]
    if len(frame) != 30 or frame.TEAM_ID.nunique() != 30 or frame.TEAM_NAME.map(canonical_team).nunique() != 30:
        issues.append({"source": source, "code": "team_identity", "detail": "Expected exactly 30 distinct teams and IDs"})
    stats = frame.drop(columns=["TEAM_ID", "TEAM_NAME", "Date", "index"], errors="ignore").apply(pd.to_numeric, errors="coerce")

    def check(code, mask, detail):
        for pos in np.flatnonzero(np.asarray(mask)):
            issues.append({"source": source, "home": str(frame.iloc[pos].TEAM_NAME), "code": code, "detail": detail})

    check("nonfinite_stats", ~np.isfinite(stats).all(axis=1), "Missing/nonnumeric/infinite team statistics")
    check("invalid_record", stats.GP.ne(stats.W + stats.L) | stats[["GP", "W", "L"]].lt(0).any(axis=1) | stats[["GP", "W", "L"]].mod(1).ne(0).any(axis=1), "GP must equal integer W + L")
    expected_pct = stats.W.div(stats.GP.replace(0, np.nan)).fillna(0)
    check("incorrect_win_pct", ~np.isclose(stats.W_PCT, expected_pct, atol=0.00051, rtol=0), "W_PCT differs from W / GP")
    check("incorrect_points", ~np.isclose(stats.PTS, 2 * stats.FGM + stats.FG3M + stats.FTM, atol=0.26, rtol=0), "PTS differs from 2*FGM + FG3M + FTM beyond rounding tolerance")
    check("incorrect_rebounds", ~np.isclose(stats.REB, stats.OREB + stats.DREB, atol=0.16, rtol=0), "REB differs from OREB + DREB")
    for made, attempted in [("FGM", "FGA"), ("FG3M", "FG3A"), ("FTM", "FTA")]:
        check("invalid_shooting", stats[made].lt(0) | stats[attempted].lt(stats[made]), f"Require 0 <= {made} <= {attempted}")
    for col in stats:
        if col.endswith("_PCT"):
            check("invalid_percentage", ~stats[col].between(0, 1), f"{col} outside [0, 1]")
        if col.endswith("_RANK"):
            check("invalid_rank", ~stats[col].between(1, 30) | stats[col].mod(1).ne(0), f"{col} must be an integer in [1, 30]")
    return issues


def odds_table_candidates(season):
    return (f"odds_{season}_new", f"odds_{season}", f"{season}_new", season)


def select_odds_table(connection, season_key):
    names = table_names(connection)
    return next((t for t in odds_table_candidates(season_key) if t in names), None)


def selected_odds_tables(names):
    """Use the same per-season precedence as Create_Games; skip legacy date copies."""
    seasons = set()
    for name in names:
        candidate = name.removeprefix("odds_").removesuffix("_new")
        if len(candidate) == 7 and candidate[:4].isdigit() and candidate[4] == "-" and candidate[5:].isdigit():
            seasons.add(candidate)
    return [next(t for t in odds_table_candidates(s) if t in names) for s in sorted(seasons)]


def audit_databases(data_dir, dates_per_year=4, datasets=None):
    """Full game-row screening plus sampled snapshots and cross-source checks."""
    from src.Utils.rest import recent_games
    from datetime import date
    data_dir = Path(data_dir)
    issues, odds_frames, dataset_frames = [], [], {}
    invalid_dataset_schemas = set()
    coverage = {}
    # mode=ro prevents SQLite from creating missing databases or mutating inputs.
    with sqlite3.connect((data_dir / "OddsData.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as con:
        for table in selected_odds_tables(table_names(con)):
            frame = read_table(con, table)
            issues.extend(validate_games(frame, f"OddsData/{table}"))
            # Keep reporting other tables even if one source has a broken schema.
            for field in ["Date", "Home", "Away", "Points", "OU", "Win_Margin", "Days_Rest_Home", "Days_Rest_Away"]:
                if field not in frame:
                    frame[field] = np.nan
            odds_frames.append(frame)
    if not odds_frames:
        raise ValueError("No season odds tables found")
    odds = pd.concat(odds_frames, ignore_index=True)
    coverage["odds"] = sample_dates_by_year(odds.Date, dates_per_year)
    with sqlite3.connect((data_dir / "dataset.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as con:
        tables = table_names(con)
        for table in (datasets if datasets is not None else [t for t in tables if t.startswith("dataset_")]):
            if table not in tables:
                raise ValueError(f"Dataset table not found: {table}")
            frame = read_table(con, table)
            dataset_frames[table] = frame
            findings = validate_games(frame, f"dataset/{table}", dataset=True)
            issues.extend(findings)
            if any(i["code"] == "missing_columns" for i in findings):
                invalid_dataset_schemas.add(table)
            coverage[table] = sample_dates_by_year(frame.get("Date", []), dates_per_year)
    if not dataset_frames:
        raise ValueError("No dataset tables found")
    dates = sorted({d for years in coverage.values() for selected in years.values() for d in selected})
    odds_lookup = defaultdict(list)
    for row in odds.to_dict("records"):
        key = (str(row["Date"])[:10], canonical_team(row["Home"]), canonical_team(row["Away"]))
        odds_lookup[key].append(row)
    with sqlite3.connect((data_dir / "TeamData.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as con:
        tables = table_names(con)
        snapshots = {}
        recent = {}
        previous_snapshots = {}
        for day in dates:
            if day not in tables:
                issues.append({"source": "TeamData", "date": day, "code": "missing_snapshot", "detail": "No team snapshot for sampled game date"})
                continue
            snapshots[day] = read_table(con, day)
            issues.extend(validate_team_snapshot(snapshots[day], f"TeamData/{day}"))
            earlier = [t for t in tables if t < day and len(t) == 10 and t[4] == "-" and t[7] == "-"]
            if earlier:
                previous_snapshots[day] = read_table(con, max(earlier))
        for table, frame in dataset_frames.items():
            if table in invalid_dataset_schemas:
                continue
            selected = {d for dates_in_year in coverage[table].values() for d in dates_in_year}
            for row in frame.loc[frame.Date.astype(str).str[:10].isin(selected)].to_dict("records"):
                day = str(row["Date"])[:10]
                home, away = canonical_team(row["TEAM_NAME"]), canonical_team(row["TEAM_NAME.1"])
                context = {"source": f"dataset/{table}", "date": day, "home": home, "away": away}
                matches = odds_lookup.get((day, home, away), [])
                if len(matches) != 1:
                    issues.append({**context, "code": "odds_match", "detail": f"Expected one source odds row, found {len(matches)}"})
                else:
                    source = matches[0]
                    fields = {"Score": "Points", "OU": "OU", "Days-Rest-Home": "Days_Rest_Home", "Days-Rest-Away": "Days_Rest_Away"}
                    for field, original in fields.items():
                        expected = source[original]
                        if "SnapshotDate" in row and "Rest" in field:
                            if day not in recent:
                                game_date = date.fromisoformat(day)
                                recent[day] = recent_games(con, game_date, set(tables),
                                                          date(game_date.year - 1, 10, 1))
                            team = home if field.endswith("Home") else away
                            expected = min(number(expected), recent[day].get(team, 7))
                        if not numerically_equal(row[field], expected):
                            issues.append({**context, "code": "source_mismatch", "detail": f"{field}={row[field]} differs from expected {original}={expected}"})
                    if not np.isfinite(number(source["Win_Margin"])) or row["Home-Team-Win"] != int(number(source["Win_Margin"]) > 0):
                        issues.append({**context, "code": "incorrect_winner", "detail": "Winner label differs from source margin"})
                snapshot_day = str(row.get("SnapshotDate", day))
                if snapshot_day not in snapshots:
                    if snapshot_day not in tables:
                        issues.append({**context, "code": "missing_snapshot", "detail": f"No snapshot for {snapshot_day}"})
                        continue
                    snapshots[snapshot_day] = read_table(con, snapshot_day)
                    issues.extend(validate_team_snapshot(snapshots[snapshot_day], f"TeamData/{snapshot_day}"))
                snapshot = snapshots[snapshot_day]
                if snapshot is None or "TEAM_NAME" not in snapshot:
                    continue
                for team, suffix in [(home, ""), (away, ".1")]:
                    matched = snapshot.loc[snapshot.TEAM_NAME.map(canonical_team).eq(team)]
                    if len(matched) != 1:
                        issues.append({**context, "code": "team_match", "detail": f"Expected one snapshot row for {team}"})
                        continue
                    original = matched.iloc[0]
                    fields = [c for c in snapshot if c + suffix in row and c not in ["Date", "TEAM_ID", "TEAM_NAME", "index"]]
                    bad = [c for c in fields if not numerically_equal(row[c + suffix], original[c])]
                    if bad:
                        issues.append({**context, "code": "feature_mismatch", "detail": f"{team} snapshot differs: {', '.join(bad)}"})
                    previous = previous_snapshots.get(day) if snapshot_day == day else None
                    if previous is not None and {"GP", "TEAM_NAME"}.issubset(previous):
                        previous_team = previous.loc[previous.TEAM_NAME.map(canonical_team).eq(team)]
                        if len(previous_team) == 1 and "GP" in original and "GP" + suffix in row:
                            if number(original.GP) > number(previous_team.iloc[0].GP) and numerically_equal(row["GP" + suffix], original.GP):
                                issues.append({**context, "code": "postgame_features", "detail": f"{team}: features match game-day GP={original.GP}, increased from previous snapshot GP={previous_team.iloc[0].GP}; review pregame cutoff"})
    counts = defaultdict(int)
    for issue in issues:
        counts[issue["code"]] += 1
    return {"coverage": coverage, "team_snapshot_dates_checked": sorted(snapshots),
            "game_rows_checked": len(odds) + sum(len(f) for f in dataset_frames.values()),
            "issue_counts": dict(sorted(counts.items())), "issues": issues}
