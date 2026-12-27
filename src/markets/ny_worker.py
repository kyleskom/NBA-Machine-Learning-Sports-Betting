"""Opt-in, foreground free NBA polling. No wagering, scraping or paid fallback."""
import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import os
import re
import sqlite3
import time

from src.forecast import EASTERN, permissions
from . import free_budget as budget, free_feeds as feeds, ny_capture as capture
from .normalize import stamp, utc
from .ny_books import canonical_book

MINUTE = timedelta(minutes=1)


def clock():
    return datetime.now(timezone.utc)


def purpose(provider, now, tips, mixed):
    """Start inside the prior minute. Late replies never enter the scheduled review."""
    for lead in (30, 2):
        if any(lead * MINUTE < tip - now <= (lead + 1) * MINUTE for tip in tips):
            return f"t{lead}"
    local = now.astimezone(EASTERN)
    if not tips or now >= max(tips) or local.hour < 9:
        return None
    if provider == "the_odds_api":
        return "board" if (local.hour, local.minute) in ((10, 0), (15, 0)) else None
    if mixed and local.minute % 5 and not any(now < tip <= now + 90 * MINUTE for tip in tips):
        return None
    return "board"


def _counter(headers, *names):
    values = []
    for name in names:
        value = str(headers.get(name, ""))
        if re.fullmatch(r"[0-9]{1,8}(?:\.0+)?", value):
            values.append(int(value.split(".")[0]))
    return min(values, default=None)


def _settle(db, rid, response):
    headers = response.get("headers", {})
    provider, status = response["provider"], response.get("http_status")
    credits = None
    if provider == "propline":
        left = _counter(headers, "x-daily-remaining", "ratelimit-remaining", "x-ratelimit-remaining")
    else:
        left = _counter(headers, "x-requests-remaining")
        credits = _counter(headers, "x-requests-last")
        # Never refund an attempt on the strength of a failed or unverified reply.
        if credits == 0 and (status != 200 or response.get("error") or not feeds.free_tier(provider, headers)):
            credits = None
    if status == 429:
        left = 0
    budget.reconcile(db, rid, size=response.get("bytes_received"), credits=credits, remaining=left)


def poll(db, provider, kind, now, *, access, fetch, clock):
    """Reserve the full possible charge first, including failed or interrupted requests."""
    day = now.astimezone(EASTERN).date()
    response = dict(provider=provider, requested_at=stamp(now), games=[], headers={})
    try:
        sources = permissions.load()
        for use in ("archive", "paper"):
            permissions.require_free(sources, [provider], use)
        if db.execute("SELECT 1 FROM blocked WHERE provider=?", (provider,)).fetchone():
            raise PermissionError("Provider blocked")
        if not os.environ.get(feeds.ENV_KEYS[provider], "").strip():
            raise PermissionError("Missing free key")
        hold = budget.protected(db, provider, now, purpose=kind, lead_minutes=1)
        rid = budget.reserve(db, provider, now, purpose=kind, hold=hold)
        try:
            response = fetch(provider, reservation=rid, opt_in=True, clock=clock)
        except feeds.FeedError as error:
            # 429 closes the current period through reconcile. An unverified
            # subscription or failed authentication needs operator attention.
            stop = error.stop and error.http_status != 429
            if stop:
                with db:
                    db.execute("INSERT OR IGNORE INTO blocked VALUES (?,?)", (provider, stamp(now)))
            response.update(error="provider_blocked" if stop else "provider_failure", http_status=error.http_status,
                            headers=error.headers or {}, bytes_received=error.bytes_received)
        _settle(db, rid, response)
    except budget.BudgetError as error:
        response.update(error="quota_gap", budget_reason=str(error), games=[])
    except PermissionError:
        blocked = db.execute("SELECT 1 FROM blocked WHERE provider=?", (provider,)).fetchone()
        response.update(error="provider_blocked" if blocked else "missing_key_or_permission")
    response.setdefault("received_at", stamp(clock()))
    capture.record(db, day, response, purpose=kind, access=access)
    error, = db.execute("SELECT error FROM polls WHERE day=? AND provider=? AND received=?",
                        (str(day), provider, stamp(response["received_at"]))).fetchone()
    return dict(provider=provider, purpose=kind, received_at=response["received_at"],
                error=error, usage=budget.usage(db, provider, now))


def notices(db, day, now):
    """Persist emitted transitions, never replay an old alert on a worker restart."""
    result = []
    board = capture.replay(db, day, now)
    with db:
        db.execute("BEGIN IMMEDIATE")
        for game in board["games"]:
            event, tip = game["event"], utc(game["tip"])
            previous = db.execute("""SELECT detail FROM notices WHERE day=? AND event=?
                AND kind!='review' ORDER BY at DESC LIMIT 1""", (str(day), event)).fetchone()
            prior = json.loads(previous[0]) if previous else {}
            offer = game["books"][capture.TARGET]
            visible = offer["status"] in ("eligible", "reference")
            price = [offer["home_odds"], offer["away_odds"]] if visible else None
            key = [price, offer["provider"], offer["reason"]] if visible else None
            if key != prior.get("key") and now < tip:
                kind = "withdrawal" if not visible else ("update" if prior.get("key") else "display")
                item = dict(kind=kind, event=event, home=game["home"], away=game["away"], key=key,
                            at=stamp(now), offer=offer, decision="PASS")
                db.execute("INSERT INTO notices VALUES (?,?,?,?,?)",
                           (str(day), event, stamp(now), kind, capture.encode(item)))
                result.append(item)
            cutoff = tip - 30 * MINUTE
            if now < cutoff or db.execute("SELECT 1 FROM notices WHERE day=? AND event=? AND kind='review'",
                                          (str(day), event)).fetchone():
                continue
            frozen = next(g for g in capture.replay(db, day, cutoff)["games"] if g["event"] == event)
            missed = now >= cutoff + MINUTE
            item = dict(kind="review", event=event, home=game["home"], away=game["away"], at=stamp(now),
                        cutoff=stamp(cutoff), decision="PASS", missed=missed, offer=frozen["books"][capture.TARGET])
            db.execute("INSERT INTO notices VALUES (?,?,?,?,?)",
                       (str(day), event, stamp(now), "review", capture.encode(item)))
            if not missed:
                result.append(item)
    return result


def tick(db, providers, *, access=(capture.TARGET,), mixed=False, once=False, clock=clock, fetch=feeds.fetch):
    """A shared UTC minute slot prevents duplicate debits across processes and restarts."""
    budget.initialize(db)
    now = utc(clock())
    day = now.astimezone(EASTERN).date()
    tips = {utc(event["tip"]) for event in capture.slate(db, day)}
    db.execute("""CREATE TABLE IF NOT EXISTS slots(
        provider TEXT, minute TEXT, PRIMARY KEY(provider, minute))""")
    polls = []
    for provider in providers:
        start = utc(clock())
        if start.astimezone(EASTERN).date() != day:
            break
        kind = purpose(provider, start, tips, mixed)
        if not kind and not once:
            continue
        minute = stamp(start.replace(second=0, microsecond=0))
        with db:
            if not db.execute("INSERT OR IGNORE INTO slots VALUES (?,?)", (provider, minute)).rowcount:
                continue
        polls.append(poll(db, provider, kind or "board", start, access=access, fetch=fetch, clock=clock))
    return dict(polls=polls, notices=notices(db, day, utc(clock())), real_money="PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("budget", help="Replay January 2027 with no API calls")
    unblock = commands.add_parser("unblock", help="After checking a dedicated free key, clear its authentication stop")
    unblock.add_argument("--provider", choices=feeds.PROVIDERS, required=True)
    unblock.add_argument("--free-only", required=True, action="store_true")
    for name in ("board", "coverage"):
        view = commands.add_parser(name)
        view.add_argument("--day", type=date.fromisoformat)
        view.add_argument("--as-of", type=datetime.fromisoformat)
        if name == "coverage":
            view.add_argument("--fourteen-slates", action="store_true",
                              help="Aggregate 14 scheduled slates starting on --day")
    for name in ("poll", "run"):
        worker = commands.add_parser(name)
        worker.add_argument("--provider", choices=feeds.PROVIDERS, action="append", required=True)
        worker.add_argument("--free-only", required=True, action="store_true",
                            help="I configured dedicated free-tier keys for these providers")
        worker.add_argument("--enable", type=canonical_book, action="append",
                            help="Additional accessible NY sportsbook. Default is DraftKings only.")
        if name == "run":
            worker.add_argument("--mixed", action="store_true", help="Poll less often outside the last 90 minutes")
    args = parser.parse_args()
    try:
        if args.action == "budget":
            output = budget.replay()
        elif args.action == "unblock":
            with closing(capture.connect()) as db, db:
                count = db.execute("DELETE FROM blocked WHERE provider=?", (args.provider,)).rowcount
                output = dict(provider=args.provider, unblocked=bool(count))
        elif args.action in ("board", "coverage"):
            now = utc(args.as_of or clock())
            day = args.day or now.astimezone(EASTERN).date()
            if args.action == "board":
                output = capture.local_board(day, now)
            else:
                if args.fourteen_slates and not args.day:
                    parser.error("--fourteen-slates requires an explicit starting --day")
                report = capture.window if args.fourteen_slates else capture.coverage
                if capture.DB_PATH.exists():
                    with closing(sqlite3.connect(capture.DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
                        output = report(db, day, now)
                else:
                    output = report(None, day, now)
        else:
            if None in (args.enable or []):
                parser.error("Unknown sportsbook or unsupported product")
            with closing(capture.connect()) as db:
                while True:
                    output = tick(db, args.provider, once=args.action == "poll",
                                  mixed=getattr(args, "mixed", False), access=[capture.TARGET, *(args.enable or [])])
                    if args.action == "poll":
                        break
                    if output["notices"] or output["polls"]:
                        print(json.dumps(output, allow_nan=False), flush=True)
                    time.sleep(max(1, 60 - clock().second))
        print(json.dumps(output, indent=2, allow_nan=False))
        if args.action == "poll" and any(p["error"] for p in output["polls"]):
            raise SystemExit(1)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
