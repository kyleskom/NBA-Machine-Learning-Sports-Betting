"""Capture official NBA observations and replay availability before a tip.

Reconstructed research data must never be presented as a live observation.
No post-game stats, starters or DNP flags are read by this module.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime
import json
import re

from .http import FeedError
from .identity import TEAM_NAMES, name_key, team_id
from .nba_reports import EASTERN, nba_daily_lineups_snapshot, official_injury_snapshot, utc_now
from .store import DB_PATH, connect, log_run, save_snapshot, timestamp

KINDS = ("injuries", "rosters", "lineups")
INJURY_STATUS_MAP = {'out':'OUT','o':'OUT','inactive':'OUT','doubtful':'DOUBTFUL',
    'questionable':'QUESTIONABLE','game time decision':'QUESTIONABLE','gtd':'QUESTIONABLE',
    'day-to-day':'QUESTIONABLE','probable':'PROBABLE','healthy':'ACTIVE','active':'ACTIVE','available':'ACTIVE'}
LINEUP_STATUS_MAP = {'confirmed':'CONFIRMED','confirmed starter':'CONFIRMED','starting':'CONFIRMED',
    'projected':'PROJECTED','projected starter':'PROJECTED','starter':'PROJECTED','expected':'PROJECTED',
    'bench':'BENCH','out':'OUT','inactive':'OUT'}


def normalize_injury_status(status):
    return INJURY_STATUS_MAP.get(str(status or '').strip().casefold(), 'UNKNOWN')


def normalize_lineup_status(status):
    return LINEUP_STATUS_MAP.get(str(status or '').strip().casefold(), 'UNKNOWN')


def _day(value):
    day = date.fromisoformat(str(value)).isoformat()
    if day != str(value):
        raise ValueError("Expected a YYYY-MM-DD game date")
    return day


def parse_snapshot(payload, kind, source, fetched_at=None):
    """Validate a single revision, leaving genuinely missing fields unknown."""
    if kind not in KINDS or not isinstance(payload.get("records"), list):
        raise ValueError("Unknown report kind or missing records")
    now = timestamp(fetched_at if fetched_at is not None else utc_now())
    published = timestamp(payload["published_at"]) if payload.get("published_at") is not None else None
    if published and published > now:
        raise ValueError("Report publication is in the future")
    effective = timestamp(payload.get("effective_at", published or now))
    day = _day(payload["game_date"])
    complete = sorted({team_id(t) for t in payload.get("complete_teams", [])})
    rows, seen = [], set()
    for raw in payload["records"]:
        tid = team_id(raw.get("team_id") or raw.get("team"))
        pid = raw.get("player_id")
        name = (raw.get("player_name") or "").strip()
        if pid and not re.fullmatch(r"nba:[1-9]\d*", pid):
            raise ValueError("Invalid NBA player identifier")
        if not pid and (kind != "injuries" or not name_key(name)):
            raise ValueError("Missing player identity")
        key = pid or (tid, name_key(name))
        if key in seen:
            raise ValueError("Conflicting or duplicate player")
        seen.add(key)
        if kind == "injuries":
            status = normalize_injury_status(raw.get("status"))
        elif kind == "lineups":
            status = normalize_lineup_status(raw.get("status"))
        else:
            status = str(raw.get("status")).upper()
            if status not in ("ACTIVE", "INACTIVE", "ROSTER"):
                status = "UNKNOWN"
        limit = raw.get("minutes_limit")
        if limit is not None:
            limit = float(limit)
            if not 0 <= limit <= 48:
                raise ValueError("Invalid regulation minutes limit")
        rows.append(dict(team_id=tid, player_id=pid, player_name=name, status=status,
                         reason=raw.get("reason"), minutes_limit=limit, game_id=raw.get("game_id"),
                         assignment=raw.get("assignment"), transaction=raw.get("transaction")))
    return dict(kind=kind, game_date=day, published_at=published, fetched_at=now,
                effective_at=effective, source=source, complete_teams=complete, records=rows)


def import_report(con, payload, kind, source, fetched_at=None):
    snapshot = parse_snapshot(payload, kind, source, fetched_at)
    snapshot["snapshot_id"] = save_snapshot(con, snapshot, payload["_artifact"])
    return snapshot


def refresh_reports(con, game_date, *, report_at=None):
    """No third-party fallback. Each provider's outcome is logged independently."""
    day = _day(game_date)
    result = {}
    slot = datetime.fromisoformat(timestamp(report_at)) if report_at is not None else None
    for source, kinds in (("nba_official_pdf", ("injuries",)),
                          ("nba_daily_lineups", ("rosters", "lineups"))):
        if slot and source != "nba_official_pdf":
            continue  # Lineup feeds cannot be reconstructed from a historical slot.
        try:
            if source == "nba_official_pdf":
                payload, fetched = official_injury_snapshot(day, slot)
                payloads = {"injuries": payload}
            else:
                payloads, fetched = nba_daily_lineups_snapshot(day)
            snapshots = [parse_snapshot(payloads[k], k, source, fetched) for k in kinds]
            if any(s["game_date"] != day for s in snapshots):
                raise ValueError("Wrong game date")
            for snap in snapshots:
                kind = snap["kind"]
                sid = save_snapshot(con, snap, payloads[kind]["_artifact"])
                count = len(snap["records"])
                log_run(con, snap["fetched_at"], source, f"{day}/{kind}", True, count)
                result[kind] = {"status": "updated", "records": count, "snapshot_id": sid}
        except (FeedError, ValueError, KeyError, TypeError, AttributeError) as exc:
            for kind in kinds:
                log_run(con, timestamp(utc_now()), source, f"{day}/{kind}", False, error=str(exc))
                result[kind] = {"status": "unavailable", "error": str(exc)}
    return result


def _revisions(con, day, cutoff, research, *, roster_history=False):
    # A missing publication timestamp can NEVER be backdated, even for research.
    condition = "game_date <= ? AND kind='rosters'" if roster_history else "game_date = ?"
    cursor = con.execute(f"""
        SELECT snapshot_id, kind, game_date, published_at, fetched_at, effective_at,
               source, complete_teams, records FROM player_report_snapshots
        WHERE {condition} AND effective_at <= ? AND coalesce(published_at, fetched_at) <= ?
          AND (? OR fetched_at <= ?)
        ORDER BY effective_at, coalesce(published_at, fetched_at), fetched_at, rowid""",
        (day, cutoff, cutoff, int(research), cutoff))
    fields = [c[0] for c in cursor.description]
    for row in cursor:
        snap = dict(zip(fields, row))
        for key in ("complete_teams", "records"):
            snap[key] = json.loads(snap[key])
        yield snap


def roster_intervals(con, game_date, decision_at, *, research=False):
    """Observed team changes, not estimates of the legal dates of trades.

    A partial lineup cannot end a player's interval by omission. The next
    different affiliation, assignment or explicit transaction supersedes it.
    """
    current, intervals = {}, []
    for snap in _revisions(con, _day(game_date), timestamp(decision_at), research, roster_history=True):
        for row in snap["records"]:
            pid = row["player_id"]
            previous = current.get(pid)
            if previous and all(row[k] == previous[k] for k in ("team_id", "assignment", "transaction")):
                continue
            start = snap["effective_at"]
            if previous:
                previous["effective_to"] = start
            entry = dict(player_id=pid, team_id=row["team_id"], assignment=row["assignment"],
                         transaction=row["transaction"], effective_from=start, effective_to=None,
                         snapshot_id=snap["snapshot_id"])
            intervals.append(entry)
            current[pid] = entry
    return intervals


def _team_status(kind, rows, complete):
    if kind == "lineups":
        statuses = {r["status"] for r in rows}
        if len(rows) == 5 and statuses in ({"CONFIRMED"}, {"PROJECTED"}):
            return rows[0]["status"]
    elif complete and all(r["status"] != "UNKNOWN" and r["player_id"] for r in rows):
        return "COMPLETE"
    return "PARTIAL" if rows else "UNKNOWN"


def availability_as_of(con, game_date, decision_at, tip_at, *, research=False):
    """Replay a slate at one cutoff. Use only the teams of the supplied tip."""
    cutoff, tip = timestamp(decision_at), timestamp(tip_at)
    if cutoff >= tip:
        raise ValueError("Decision must precede tip")
    day = _day(game_date)
    if datetime.fromisoformat(tip).astimezone(EASTERN).date().isoformat() != day:
        raise ValueError("Game date must match Eastern tip date")
    revisions = list(_revisions(con, day, cutoff, research))
    # Name-only PDFs can link to a unique same-team ID known at the cutoff.
    identities = defaultdict(set)
    for snap in revisions:
        if snap["kind"] == "rosters":
            for r in snap["records"]:
                identities[r["team_id"], name_key(r["player_name"])].add(r["player_id"])
    teams = {tid: {} for tid in TEAM_NAMES}
    changes = []
    for kind in KINDS:
        latest, previous, complete, meta = {}, {}, [], {}
        for snap in revisions:
            if snap["kind"] != kind:
                continue
            latest = defaultdict(list)
            for row in snap["records"]:
                tid = row["team_id"]
                name = name_key(row["player_name"])
                matches = identities[tid, name]
                if row["player_id"] is None and len(matches) == 1:
                    row["player_id"] = next(iter(matches))
                key = (tid, row["player_id"] or name)
                if key in previous and previous[key] != row["status"]:
                    changes.append(dict(kind=kind, team_id=tid, player_id=row["player_id"],
                                        player_name=row["player_name"], previous=previous[key],
                                        status=row["status"], effective_at=snap["effective_at"],
                                        fetched_at=snap["fetched_at"], snapshot_id=snap["snapshot_id"]))
                previous[key] = row["status"]
                latest[tid].append(row)
            meta = {k: v for k, v in snap.items() if k not in ("records", "complete_teams")}
            complete = snap["complete_teams"]
        for tid, team in teams.items():
            rows = latest.get(tid, [])
            team[kind] = {"status": "UNKNOWN", "records": []}
            if rows or tid in complete:
                team[kind] = {**meta, "records": rows, "status": _team_status(kind, rows, tid in complete)}
    return {"mode": "research" if research else "live", "game_date": day,
            "decision_at": cutoff, "tip_at": tip, "teams": teams, "changes": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--decision-at")
    parser.add_argument("--tip-at")
    parser.add_argument("--report-at", help="Fetch only the NBA injury PDF at this offset-aware quarter hour")
    parser.add_argument("--research", action="store_true")
    args = parser.parse_args()
    if bool(args.decision_at) != bool(args.tip_at) or (args.research and not args.decision_at):
        parser.error("Replay requires both --decision-at and --tip-at")
    if args.report_at and args.decision_at:
        parser.error("Collect an archive slot separately from offline replay")
    with closing(connect(args.db)) as con:
        if args.decision_at:
            result = availability_as_of(con, args.date, args.decision_at, args.tip_at, research=args.research)
        else:
            result = refresh_reports(con, args.date, report_at=args.report_at)
        print(json.dumps(result, indent=2))
        if not args.decision_at and any(r["status"] != "updated" for r in result.values()):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
