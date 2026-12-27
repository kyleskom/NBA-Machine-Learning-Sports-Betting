"""Durable free-tier budgets for the new collector. No feed or key access.

PropLine counts requests and compressed bytes per UTC day. The Odds API
counts credits per month. A board here means h2h for at most ten books.
Use one shared private database per installation and isolated free keys.
"""
from collections import Counter
from datetime import datetime, time, timedelta, timezone

from src.forecast import EASTERN
from . import store

UTC = timezone.utc
LIMITS = {"propline": 1_000, "the_odds_api": 500}
MAX_BYTES = 5_000_000
DAILY_BYTES = 5_000_000_000
RECHECKS = 60
SCORES = 32  # 16 completed-score requests at two credits each.
PURPOSES = ("board", "t30", "t2", "recheck", "score", "retry")


class BudgetError(ValueError):
    """The collector must stop or skip this request, never upgrade plans."""


def initialize(db):
    if db.in_transaction:
        raise BudgetError("Initialize outside the caller transaction")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS free_reservations (
            id INTEGER PRIMARY KEY, provider TEXT NOT NULL, period TEXT NOT NULL,
            reserved_at TEXT NOT NULL, purpose TEXT NOT NULL, credits INTEGER NOT NULL,
            bytes INTEGER NOT NULL, settled INTEGER NOT NULL DEFAULT 0, ceiling INTEGER
        );
        CREATE INDEX IF NOT EXISTS free_period ON free_reservations(provider, period);
    """)


def _utc(instant):
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise BudgetError("A timezone-aware timestamp is required")
    return instant.astimezone(UTC)


def _window(provider, now):
    start = _utc(now).replace(hour=0, minute=0, second=0, microsecond=0)
    if provider == "propline":
        return start, start + timedelta(days=1)
    if provider == "the_odds_api":
        start = start.replace(day=1)
        return start, (start + timedelta(days=32)).replace(day=1)
    raise BudgetError("No free budget for this provider")


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise BudgetError("Invalid quota amount")
    return value


def usage(db, provider, now):
    """Include outstanding attempts, even after a crash or a response timeout."""
    start, _ = _window(provider, now)
    period = start.date().isoformat()
    requests, credits, size, pending, ceiling = db.execute("""
        SELECT COUNT(*), COALESCE(SUM(credits),0), COALESCE(SUM(bytes),0),
               COALESCE(SUM(1-settled),0), MIN(ceiling)
        FROM free_reservations WHERE provider=? AND period=?
    """, (provider, period)).fetchone()
    limit = LIMITS[provider]
    if ceiling is not None:
        limit = min(limit, ceiling)
    return dict(period=period, requests=requests, credits=credits, bytes=size, pending=pending,
                remaining=max(0, limit - credits))


def reserve(db, provider, now, *, purpose="board", max_bytes=MAX_BYTES, credits=1, hold=0):
    """Commit the full possible charge *before* one network attempt, including retries."""
    if db.in_transaction or purpose not in PURPOSES:
        raise BudgetError("Require an independent reservation and a known purpose")
    _integer(hold)
    _integer(max_bytes, 1)
    _integer(credits, 1)
    if provider == "propline" and credits != 1:
        raise BudgetError("One PropLine request per reservation")
    if provider == "the_odds_api" and purpose == "score" and credits != 2:
        raise BudgetError("Completed scores require two credits")
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = usage(db, provider, now)
        if credits + hold > current["remaining"]:
            raise BudgetError("Free request or credit quota exhausted or protected")
        if provider == "propline" and current["bytes"] + max_bytes + hold * MAX_BYTES > DAILY_BYTES:
            raise BudgetError("Free bandwidth exhausted or protected")
        return db.execute("""
            INSERT INTO free_reservations(provider,period,reserved_at,purpose,credits,bytes)
            VALUES (?,?,?,?,?,?)
        """, (provider, current["period"], _utc(now).isoformat(), purpose, credits, max_bytes)).lastrowid


def reconcile(db, reservation_id, *, size, credits=None, remaining=None):
    """Settle once using wire bytes and authenticated quota headers, if known.

    Unknown amounts retain the reservation. A larger than anticipated debit
    stops this provider for the period. Late headers cannot raise a ceiling.
    """
    if db.in_transaction:
        raise BudgetError("Reconcile outside the caller transaction")
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("""SELECT provider, period, credits, bytes FROM free_reservations
                            WHERE id=? AND settled=0""", (reservation_id,)).fetchone()
        if row is None:
            raise BudgetError("Missing or already settled reservation")
        provider, period, reserved, maximum = row
        size = maximum if size is None else _integer(size)
        charge = reserved if credits is None else _integer(credits)
        if provider == "propline":
            charge = max(charge, 1)
        ceiling = None
        if remaining is not None:
            # Other in-flight calls might still be absent from this header.
            settled, = db.execute("""SELECT COALESCE(SUM(credits),0) FROM free_reservations
                WHERE provider=? AND period=? AND settled=1""", (provider, period)).fetchone()
            ceiling = settled + charge + _integer(remaining)
        oversized = size > maximum or charge > reserved
        db.execute("""UPDATE free_reservations SET credits=?, bytes=?, settled=1, ceiling=?
                      WHERE id=?""", (charge, size, 0 if oversized else ceiling, reservation_id))
    if oversized:
        raise BudgetError("Unexpected response size or credit charge, free polling suspended")


def _slates(start, end):
    # Evening ET games may fall on the next UTC date. Include the prior slate.
    first = start.astimezone(EASTERN).date()
    last = end.astimezone(EASTERN).date()
    years = {}
    for day in (first, last):
        year = day.year - int(day.month < 7)
        if year not in years:
            years[year] = store.calendar(day)
            if years[year] is None:
                raise BudgetError("Missing local season calendar")
    return {day: [datetime.fromisoformat(game["date"]) for game in games]
            for season in years.values() for day, games in season.items()
            if first <= day <= last and games}


def _slots(tips, start, end, lead_minutes=0):
    _integer(lead_minutes)
    tips = {_utc(t).replace(second=0, microsecond=0) for t in tips}
    return {f"t{lead}": {t for tip in tips
                         if start <= (t := tip - timedelta(minutes=lead + lead_minutes)) < end}
            for lead in (30, 2)}


def protected(db, provider, now, tips=None, *, purpose="board", lead_minutes=0):
    """Credits to hold back for later polls in this period, excluding this poll.

    Supply the full updated tip list for delayed games, otherwise use the
    bundled calendar. Use lead_minutes=1 to poll at T-31/T-3. T-30 has
    priority over optional T-2 when funds run low.
    """
    if purpose not in PURPOSES:
        raise BudgetError("Unknown quota purpose")
    start, end = _window(provider, now)
    if tips is None:
        tips = (tip for games in _slates(start, end).values() for tip in games)
    minute = _utc(now).replace(second=0, microsecond=0)
    slots = _slots(tips, minute, end, lead_minutes)
    if purpose in slots:
        slots[purpose].discard(minute)
    hold = len(slots["t30"]) + (0 if purpose == "t30" else len(slots["t2"]))
    spent = dict(db.execute("""SELECT purpose, SUM(credits) FROM free_reservations
        WHERE provider=? AND period=? GROUP BY purpose""", (provider, start.date().isoformat())))
    hold += max(0, RECHECKS - spent.get("recheck", 0) - int(purpose == "recheck"))
    if provider == "the_odds_api":
        hold += max(0, SCORES - spent.get("score", 0) - 2 * int(purpose == "score"))
    return hold


def replay(year=2027, month=1):
    """Count whole-board polls in a UTC billing month using bundled Eastern slates."""
    start, end = _window("the_odds_api", datetime(year, month, 1, tzinfo=UTC))
    slates = _slates(start, end)
    games = [tip for day, tips in slates.items() if (day.year, day.month) == (year, month) for tip in tips]
    slots = _slots((tip for tips in slates.values() for tip in tips), start, end)
    calls = {key: Counter() for key in ("every_minute", "mixed", "near_30s")}
    for day, tips in slates.items():
        tick = datetime.combine(day, time(9), EASTERN).astimezone(UTC)
        last = max(tips)
        while tick < last:
            if start <= tick < end:
                active = any(tick < tip <= tick + timedelta(minutes=90) for tip in tips)
                regular = int(tick.minute % 5 == 0)
                calls["every_minute"][tick.date()] += 1
                calls["mixed"][tick.date()] += 1 if active else regular
                calls["near_30s"][tick.date()] += 2 if active else regular
            tick += timedelta(minutes=1)
    propline = {}
    for policy, daily in calls.items():
        peak = max(daily.values(), default=0)
        propline[policy] = dict(requests=sum(daily.values()), peak=peak, peak_reserved_bytes=peak * MAX_BYTES,
                                over_limit_days=sum(n > LIMITS["propline"] for n in daily.values()))
    credits = dict(t30=len(slots["t30"]), t2=len(slots["t2"]), daytime=2 * (end - start).days,
                   recheck=RECHECKS, scores=SCORES)
    balance = LIMITS["the_odds_api"] - sum(credits.values())
    credits.update(retries=max(0, balance), shortfall=max(0, -balance))
    return dict(month=start.strftime("%Y-%m"), games=len(games), distinct_tips=len(set(games)),
                propline=propline, the_odds_api=credits)
