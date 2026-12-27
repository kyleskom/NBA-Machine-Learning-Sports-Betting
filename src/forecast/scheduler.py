"""Local, restartable NBA collection. Use run for a worker or tick for one poll."""
import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import time
import traceback

from src import markets
from src.markets.normalize import stamp, utc
from src.markets.store import calendar
from src.Players import store
from src.Players.reports import refresh_reports
from . import EASTERN, ROOT, capture, pilot

REPORT = ROOT / "Data/Backtests/capture-pilot.json"


def clock():
    return datetime.now(timezone.utc)


@dataclass(frozen=True, order=True)
class Job:
    due: datetime
    day: str
    kind: str
    deadline: datetime

    @property
    def key(self):
        return (self.day, self.kind, stamp(self.due))


def schedule(con, dates, now, started):
    """UTC arithmetic remains correct across DST and the previous local day."""
    jobs = set()
    today = now.astimezone(EASTERN).date()
    for day, rows in dates.items():
        if not -1 <= (day - today).days <= 2:
            continue
        tips = set(pilot.fixtures(con, day, rows, now).values())
        if not tips:
            continue
        for tip in tips:
            for minutes in markets.WINDOWS:
                cutoff = tip - timedelta(minutes=minutes)
                # Start inside the five-minute freshness limit, allowing time
                # for both feeds to finish BEFORE the benchmark.
                # Stagger tomorrow's slate between the current slate's
                # two-minute window and other simultaneous deadlines.
                lead = 160 if minutes == 1440 else 100
                jobs.add(Job(cutoff - timedelta(seconds=lead), str(day), "window", cutoff))
            # Check for lineup and injury changes just after quarter hours
            # during the final 90 minutes. One refresh serves the whole slate.
            slot = tip.replace(minute=tip.minute // 15 * 15, second=0, microsecond=0)
            while slot >= tip - timedelta(minutes=90):
                due = slot + timedelta(minutes=1)
                if due < tip:
                    jobs.add(Job(due, str(day), "news", min(tip, due + timedelta(minutes=2))))
                slot -= timedelta(minutes=15)
        if day == started.astimezone(EASTERN).date() and max(tips) > started:
            jobs.add(Job(started, str(day), "warmup", min(max(tips), started + timedelta(minutes=5))))
        for hours in (4, 10):
            due = max(tips) + timedelta(hours=hours)
            jobs.add(Job(due, str(day), "finals", due + timedelta(hours=3)))
    for when, detail in con.execute("""SELECT recorded_at, detail FROM ticket_events t
        WHERE policy=? AND stage='signal' AND NOT EXISTS (
          SELECT 1 FROM ticket_events e WHERE e.game_id=t.game_id AND e.policy=t.policy
          AND e.stage IN ('fill','closed'))""", (capture.POLICY,)):
        signal = json.loads(detail)
        tip = utc(signal["tip"])
        due = utc(when) + timedelta(seconds=signal["delay_seconds"] + 5)
        jobs.add(Job(due, str(tip.astimezone(EASTERN).date()), "recheck",
                     min(tip, utc(when) + timedelta(seconds=signal["expires_seconds"]))))
    return sorted(job for job in jobs if job.deadline > max(started, now, job.due))


def initialize(con):
    capture.initialize(con)
    con.execute("""CREATE TABLE IF NOT EXISTS capture_jobs (
        day TEXT, kind TEXT, due TEXT, started_at TEXT, finished_at TEXT,
        result TEXT, PRIMARY KEY(day,kind,due))""")


def pending(con, jobs, now):
    # A crashed worker can retry an unfinished job until its real deadline.
    done = {tuple(row) for row in con.execute(
        "SELECT day,kind,due FROM capture_jobs WHERE finished_at IS NOT NULL AND due>=?",
        (stamp(now - timedelta(hours=4)),))}
    return [job for job in jobs if job.key not in done]


def statuses(players, day):
    # Ignore publication-only revisions. Absence of a previously listed
    # player is a change worth observing, never an inference of health.
    now = stamp(clock())
    return dict(players.execute("""SELECT kind, records FROM (
        SELECT kind, records, ROW_NUMBER() OVER (PARTITION BY kind ORDER BY
            effective_at DESC, fetched_at DESC, rowid DESC) AS rank
        FROM player_report_snapshots WHERE game_date=? AND effective_at<=? AND fetched_at<=?
    ) WHERE rank=1""", (day, now, now)))


def execute(con, players, job):
    reports = {}
    if job.kind in ("window", "warmup", "news"):
        before = statuses(players, job.day)
        reports = refresh_reports(players, job.day)
        if job.kind == "news" and before == statuses(players, job.day):
            return dict(reports=reports, outcome="no_change")
    day = date.fromisoformat(job.day)
    result = capture.capture(con, players, day, reports=reports,
                             forecast_enabled=job.kind not in ("recheck", "finals"))
    request = result["request"]
    return dict(reports=reports, request_id=request["id"], outcome=request["outcome"],
                received_at=request["received_at"], before_deadline=utc(request["received_at"]) <= job.deadline,
                forecast_error=result["forecast_error"],
                actions=[d["paper_action"] for d in result["decisions"] if d["paper_action"] != "pass"])


def tick(con, players, dates, started):
    """Perform at most one batch, then recalculate after any new tips or signals."""
    now = clock()
    return dispatch(con, schedule(con, dates, now, started), now, lambda job: execute(con, players, job))


def dispatch(con, scheduled, now, action):
    """Claim and log a scheduled batch. Other studies use distinct job kinds."""
    jobs = pending(con, scheduled, now)
    ready = [job for job in jobs if job.due <= now]
    if not ready:
        return min(60, max(1, (jobs[0].due - now).total_seconds())) if jobs else 60
    job = min(ready, key=lambda item: (item.kind.rsplit("-", 1)[-1] in ("news", "finals"), item.deadline))
    with con:
        con.execute("INSERT OR REPLACE INTO capture_jobs VALUES (?,?,?,?,NULL,NULL)", (*job.key, stamp(now)))
    try:
        result = action(job)
    except Exception as error:
        traceback.print_exc()
        result = dict(outcome="error", error=type(error).__name__)
    with con:
        con.execute("UPDATE capture_jobs SET finished_at=?,result=? WHERE day=? AND kind=? AND due=?",
                    (stamp(clock()), json.dumps(result), *job.key))
    print(json.dumps(dict(day=job.day, kind=job.kind, due=stamp(job.due), **result)), flush=True)
    return 0


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def worker_lock(con):
    import fcntl
    # The OS releases this lock even on an abrupt exit. Avoid concurrent
    # network requests when a timer overlaps a manual tick.
    db = Path(con.execute("PRAGMA database_list").fetchone()[2])
    lock = db.with_suffix(".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except OSError:
        lock.close()
        raise


def worker(con, players, dates, path, once=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with worker_lock(con):
        started, cohort = pilot.load(con)
        refresh = None
        while True:
            wait = tick(con, players, dates, started)
            now = clock()
            if wait and (refresh is None or now >= refresh):
                data = pilot.report(con, players, now)
                write_report(path, data)
                refresh = now + timedelta(minutes=15)
                if data["completed_slates"] == len(cohort):
                    refresh = datetime.max.replace(tzinfo=timezone.utc)
                wait = max(0, wait - (clock() - now).total_seconds())
            if once:
                return
            if wait:
                time.sleep(wait)
                dates = calendar(clock().astimezone(EASTERN).date()) or dates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "status", "run", "tick"])
    parser.add_argument("--markets-db", type=Path, default=markets.DB_PATH)
    parser.add_argument("--players-db", type=Path, default=store.DB_PATH)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    with closing(markets.connect(args.markets_db)) as con, closing(store.connect(args.players_db)) as players:
        initialize(con)
        now = clock()
        dates = calendar(now.astimezone(EASTERN).date()) or {}
        if args.action == "start":
            pilot.start(con, dates, now)
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='capture_pilot'").fetchone():
            parser.error("Run python -m src.forecast.scheduler start to register the pilot first")
        if args.action in ("tick", "run"):
            return worker(con, players, dates, args.report, once=args.action == "tick")
        data = pilot.report(con, players, now)
        jobs = pending(con, schedule(con, dates, now, utc(data["started_at"])), now)
        data["next"] = [j.key for j in jobs[:5]]
        data["recent"] = [dict(r) for r in con.execute(
            "SELECT day,kind,started_at,finished_at,result FROM capture_jobs ORDER BY started_at DESC LIMIT 5")]
        for job in data["recent"]:
            if job["result"]:
                job["result"] = json.loads(job["result"])
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
