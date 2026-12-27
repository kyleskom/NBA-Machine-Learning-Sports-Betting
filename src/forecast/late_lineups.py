"""Separate 6:45 pm ET injury replay and receipt-only pre-tip starter checks."""
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.Players.reports import availability_as_of
from src.Players.store import DB_PATH, timestamp
from . import ROOT, availability
from .train import KEY

SNAPSHOT = ROOT / "Data/history/late-lineups.csv.gz"
COLUMNS = [name.replace("report_", "late_") for name in availability.COLUMNS]
FEATURES = COLUMNS + [name + "_sum" for name in COLUMNS]


def build(rows, baseline, reports, players=DB_PATH):
    """Reproject the same historical rotations at 6:45 Eastern, at least 15 minutes before tip."""
    if not rows.index.equals(baseline.index) or rows.duplicated(KEY).any():
        raise ValueError("Misaligned baseline reports")
    updated, audit, _, _ = availability.build_reports(
        rows, rows, players, reports, report_hour=18, min_lead_minutes=15, evaluate=False)
    before = baseline.loc[updated.index, updated.columns]
    delta = updated - before
    delta.columns = FEATURES
    audit = audit.rename(columns={"cutoff": "decision_at"}).drop(columns="tip")
    result = rows[KEY + ["cutoff", "tip"]].merge(audit, on=KEY, how="left", validate="one_to_one")
    result.index = rows.index
    result["status"] = result.status.fillna("missing report")
    return result.join(delta.mask(delta.abs() < 1e-10, 0.))


def load(rows, path=SNAPSHOT):
    """Validate paired cutoffs and leave missing updates unknown, never unchanged."""
    data = pd.read_csv(path, float_precision="round_trip")
    keys = KEY + ["cutoff", "tip"]
    if rows.duplicated(KEY).any() or not rows[keys].reset_index(drop=True).equals(data[keys]):
        raise ValueError("Late injury snapshot does not match archived games")
    covered = data.status.eq("eligible")
    evidence = data.loc[covered]
    if evidence.empty:
        raise ValueError("No eligible late injuries")
    decision = pd.to_datetime(evidence.Date.map(lambda day: availability.cutoff(day, 18)), utc=True)
    quarter = pd.Timedelta(minutes=15)
    # Require explicit offsets. In particular, a timezone-free publication
    # string must never be interpreted as UTC.
    published = pd.to_datetime(evidence.published.map(timestamp), utc=True)
    fetched = pd.to_datetime(evidence.fetched.map(timestamp), utc=True)
    tip = pd.to_datetime(evidence.tip.map(timestamp), utc=True)
    if not (evidence.cutoff.eq((decision - pd.Timedelta(hours=2)).map(timestamp))
            & evidence.decision_at.eq(decision.map(timestamp)) & published.between(decision - quarter, decision)
            & tip.ge(decision + quarter) & fetched.ge(published)
            & evidence.digest.str.fullmatch("[a-f0-9]{64}", na=False)).all():
        raise ValueError("Invalid late injury evidence")
    if not np.isfinite(evidence[FEATURES]).all().all() or data.loc[~covered, FEATURES].notna().any().any():
        raise ValueError("Invalid late injury changes")
    return data[FEATURES].assign(late_covered=covered.astype(int)).set_axis(rows.index)


def _project(games, path, observed):
    # An explicit late check can be closer to tip than the scheduled forecast.
    _, _, _, players = availability.build_reports(
        games, games, path, path, evaluate=False, observed=observed, projected=True,
        min_lead_minutes=1)
    return players.rename(columns={"adjusted": "minutes"})


def starter_check(games, observed, players=None, path=DB_PATH):
    """Compare actual pregame confirmations against five highest estimated minutes.

    Optional player forecasts must be from the same decision. By default the
    ordinary injury-adjusted rotation is reconstructed from actual receipts.
    A projected lineup, partial revision or missing player is never a confirmation.
    """
    decision = timestamp(observed)
    observed = pd.Timestamp(decision)
    if games.empty:
        return pd.DataFrame()
    if players is None:
        players = _project(games, path, observed)
    projections = {}
    if not players.empty:
        if players.duplicated(["Date", "team", "pid"]).any() or not players.minutes.between(0, 48).all():
            raise ValueError("Invalid pregame minutes")
        for key, group in players.groupby(["Date", "team"]):
            projections[key] = group.set_index("pid").minutes.sort_index()
    output = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        for game in games.itertuples():
            replay = availability_as_of(con, game.Date, observed, game.tip)
            ids = {r["game_id"] for name in (game.Home, game.Away)
                   for r in replay["teams"][team_id(name)]["lineups"]["records"]}
            if len(ids) > 1:
                raise ValueError("Multiple games in lineup")
            for side in ("Home", "Away"):
                tid = team_id(getattr(game, side))
                team = replay["teams"][tid]
                lineup = team["lineups"]
                status = lineup["status"]
                starters = sorted(r["player_id"] for r in lineup["records"])
                minutes = projections.get((game.Date, tid), pd.Series(dtype=float))
                projected = minutes[minutes > 0].nlargest(5).index.tolist()
                overlap = total = None
                if status == "CONFIRMED" and len(projected) == 5:
                    overlap = len(set(starters).intersection(projected))
                    total = minutes.reindex(starters).sum(min_count=5)
                changes = [r for r in replay["changes"] if r["kind"] == "injuries"
                           and r["team_id"] == tid and r["previous"] in availability.WEIGHTS]
                output.append(dict(
                    Date=game.Date, Home=game.Home, Away=game.Away, team=tid, side=side,
                    decision_at=decision, tip=timestamp(game.tip), lineup_status=status,
                    lineup_fetched=lineup.get("fetched_at"), lineup_snapshot=lineup.get("snapshot_id"),
                    starters=" ".join(starters), projected=" ".join(projected),
                    starter_overlap=overlap, starter_minutes=total,
                    injury_published=team["injuries"].get("published_at"),
                    injury_fetched=team["injuries"].get("fetched_at"),
                    late_outs=sum(r["status"] == "OUT" for r in changes),
                    late_active=sum(r["status"] == "ACTIVE" for r in changes)))
    return pd.DataFrame(output)
