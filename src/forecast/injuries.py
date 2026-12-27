"""Optional pregame injury features for dataset creation, fitting and live forecasts."""
from contextlib import closing
from datetime import datetime
import json
import sqlite3

import pandas as pd

from src.Players.archive import schedule
from src.Players.store import DB_PATH, connect, timestamp
from . import EASTERN, INJURY_BUNDLE, availability
from .features import REPORT, REPORT_TOTAL, build
from .model import predict
from .train import KEY, historical, signal

TABLE = "dataset_injuries"
COLUMNS = REPORT + REPORT_TOTAL


def create_dataset(path=DB_PATH):
    """Keep the optional inputs separate so missing reports never drop default games."""
    rows, _ = historical()
    features, audit, _, _ = availability.build_reports(rows, schedule(), path, path, evaluate=False)
    if features.empty:
        raise ValueError("No covered games. Backfill NBA reports and player logs first.")
    evidence = audit.loc[audit.status == "eligible", KEY + ["published", "cutoff", "tip", "digest"]]
    table = rows.loc[features.index, KEY].join(features).merge(evidence, on=KEY, validate="one_to_one")
    if len(table) != len(features):
        raise ValueError("Incomplete injury dataset")
    with closing(connect(path)) as db:
        table.to_sql("_injury_staging", db, if_exists="replace", index=False)
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(f"DROP TABLE IF EXISTS {TABLE}")
            db.execute(f"ALTER TABLE _injury_staging RENAME TO {TABLE}")
    print(f"Wrote {len(table)} covered games to {TABLE} in {path}")


def validate_afternoon(frame, *, check_publication=True):
    """Check the original historical report window in absolute time on reload."""
    cutoff = pd.to_datetime(frame.cutoff.map(timestamp), utc=True)
    tip = pd.to_datetime(frame.tip.map(timestamp), utc=True)
    expected = pd.to_datetime(frame.Date.map(availability.cutoff), utc=True)
    valid = (cutoff.eq(expected) & tip.ge(cutoff + pd.Timedelta(minutes=30))
             & tip.dt.tz_convert(EASTERN).dt.strftime("%Y-%m-%d").eq(frame.Date))
    if check_publication:
        published = pd.to_datetime(frame.published.map(timestamp), utc=True)
        valid &= published.between(cutoff - pd.Timedelta(minutes=15), cutoff)
    if not valid.all():
        raise ValueError("Invalid pregame injury cutoff")


def attach(rows, path=DB_PATH):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        frame = pd.read_sql_query(f"SELECT * FROM {TABLE}", db)
    validate_afternoon(frame)
    return rows.merge(frame[KEY + COLUMNS + ["cutoff", "tip"]], on=KEY, validate="one_to_one", how="inner")


def inputs(frame, reports, *, totals=True, base=None):
    if not frame.index.equals(reports.index):
        raise ValueError("Injury inputs do not match games")
    features = build(frame, totals=totals) if base is None else base.loc[frame.index]
    return features.join(reports[COLUMNS])


def apply(rows, frame, day, *, path=DB_PATH, bundle_path=INJURY_BUNDLE, families=(), base=None):
    """Score eligible games as one batch per model. Keep one standard fallback per game."""
    if families:
        from . import margins, player_models
        bundle_path = bundle_path.parent / "players" / "models.json"
    if not bundle_path.is_file():
        raise ValueError("Train first with python -m src.forecast.train --injuries" +
                         (" --compare" if families else ""))
    bundle = json.loads(bundle_path.read_text())
    if bundle["through"] >= day.isoformat() or (not families and (
            bundle["version"] != 1 or bundle["moneyline"]["name"] != "injury_moneyline"
            or bundle["totals"]["name"] != "injury_total")):
        raise ValueError("Incompatible injury model or cutoff")
    observed = min(datetime.fromisoformat(r["observed"]) for r in rows)
    if observed.astimezone(EASTERN).date() != day:
        raise ValueError("Inconsistent slate date")
    games = pd.DataFrame([dict(Date=day.isoformat(), Home=r["home"], Away=r["away"],
                               tip=datetime.fromisoformat(r["tip"])) for r in rows], index=frame.index)
    if not path.is_file():
        return [dict(row, injury_status="missing player database") for row in rows]
    extra, audit, _, _ = availability.build_reports(
        games, games, path, path, observed=observed, evaluate=False)
    output = [[] for _ in rows]
    covered = []
    for i, info in enumerate(audit.itertuples()):
        reason = info.status
        if reason == "eligible":
            if info.home_gap <= frame.at[i, "Days-Rest-Home"] and info.away_gap <= frame.at[i, "Days-Rest-Away"]:
                covered.append(i)
                continue
            reason = "player logs behind team history"
        output[i].append(dict(rows[i], injury_status=reason))
    if covered:
        priced = [i for i in covered if rows[i]["total"] is not None]
        features = inputs(frame.loc[covered], extra.loc[covered], totals=None, base=base)
        if families:
            features = features.join(player_models.history(
                games.loc[covered], path, observed, rounded_transfers=bundle.get("rounded_transfers", False)))
        for family in families or ("ridge",):
            def score(x, task):
                if families:
                    return player_models.predict(x, task, family, bundle, bundle_path.parent)
                return predict(x, bundle["moneyline" if task == "moneyline" else "totals"])

            over = dict(zip(priced, score(features.loc[priced], "total"), strict=True)) if priced else {}
            margin = {}
            if families and "margin" in bundle["models"][family]:
                estimates = margins.predict(features, family, bundle, bundle_path.parent)
                margin = dict(zip(covered, estimates, strict=True))
            prefix = f"injuries-{family}-" if families else "injuries-v1-"
            for i, prob in zip(covered, score(features, "moneyline"), strict=True):
                info, row = audit.iloc[i], rows[i]
                details = {}
                if i in margin:
                    details["home_margin"] = float(margin[i])
                    if row.get("home_handicap") is not None:
                        details.update(margins.cover(margin[i], row["home_handicap"], family, bundle))
                    spec = bundle["models"][family]["moneyline"]
                    details["ensemble_size"] = len(spec["seeds"])
                    details["calibrated_through"] = spec["calibration"]["through"]
                    details["movement_books"] = {name: int(features.at[i, name + "_books"])
                                                  for name in player_models.MOVEMENT if not name.endswith("_books")}
                output[i].append(dict(row, **details, model=prefix + bundle["data_sha256"][:12],
                    injury_status="applied", injury_published=info.published,
                    injury_received=info.fetched, injury_players_matched=int(info.matched),
                    injury_digest=info.digest, home_probability=float(prob),
                    over_probability=float(over[i]) if i in over else None,
                    paper_side=signal(prob, row["home_odds"], row["away_odds"])))
    return [row for group in output for row in group]
