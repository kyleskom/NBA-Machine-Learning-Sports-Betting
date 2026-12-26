"""Optional pregame injury features for dataset creation, fitting and live forecasts."""
from contextlib import closing
from datetime import datetime
import json
import sqlite3

import pandas as pd

from src.Players.archive import schedule
from src.Players.store import DB_PATH, connect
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


def attach(rows, path=DB_PATH):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        frame = pd.read_sql_query(f"SELECT * FROM {TABLE}", db)
    if not ((frame.published <= frame.cutoff) & (frame.cutoff < frame.tip)).all():
        raise ValueError("Invalid pregame injury cutoff")
    return rows.merge(frame[KEY + COLUMNS], on=KEY, validate="one_to_one", how="inner")


def inputs(frame, reports, *, totals=True):
    if not frame.index.equals(reports.index):
        raise ValueError("Injury inputs do not match games")
    return build(frame, totals=totals).join(reports[COLUMNS])


def apply(rows, frame, day, *, path=DB_PATH, bundle_path=INJURY_BUNDLE):
    """Replace only covered predictions. Preserve the default row and explain every fallback."""
    if not bundle_path.is_file():
        raise ValueError("Train the injury model with python -m src.forecast.train --injuries first")
    bundle = json.loads(bundle_path.read_text())
    if (bundle["version"] != 1 or bundle["through"] >= day.isoformat()
            or bundle["moneyline"]["name"] != "injury_moneyline"
            or bundle["totals"]["name"] != "injury_total"):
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
    output = []
    for i, row in enumerate(rows):
        info = audit.iloc[i]
        if info.status != "eligible":
            output.append(dict(row, injury_status=info.status))
            continue
        if (info.home_gap > frame.at[i, "Days-Rest-Home"] or info.away_gap > frame.at[i, "Days-Rest-Away"]):
            output.append(dict(row, injury_status="player logs behind team history"))
            continue
        line = row["total"] is not None
        x = inputs(frame.loc[[i]], extra.loc[[i]], totals=line)
        p = float(predict(x, bundle["moneyline"])[0])
        over = float(predict(x, bundle["totals"])[0]) if line else None
        output.append(dict(row, model="injuries-v1-" + bundle["data_sha256"][:12],
                           injury_status="applied", injury_published=info.published,
                           injury_received=info.fetched, injury_players_matched=int(info.matched),
                           injury_digest=info.digest, home_probability=p, over_probability=over,
                           paper_side=signal(p, row["home_odds"], row["away_odds"])))
    return output
