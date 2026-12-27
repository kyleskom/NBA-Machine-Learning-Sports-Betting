"""Point-in-time views over append-only slate snapshots."""
from collections import defaultdict
from datetime import timedelta
import math

from src.Players.identity import team_name
from .normalize import MARKETS, live_status, stamp, utc
from .store import calendar

WINDOWS = (1440, 360, 90, 30, 10, 2)


def _latest(con, day, as_of):
    return con.execute("""SELECT id, outcome, received_at, rejected, schedule_json IS NOT NULL AS has_schedule
        FROM requests WHERE day=? AND received_at<=? ORDER BY received_at DESC LIMIT 1""",
        (day.isoformat(), stamp(as_of))).fetchone()


def _pairs(con, event, as_of, max_age):
    pairs = defaultdict(dict)
    for row in con.execute("""SELECT * FROM quotes
            WHERE request_id=? AND game_id=? AND period='full_game' AND status='open' ORDER BY book, market""",
            (event["request_id"], event["game_id"])):
        pairs[row["book"], row["market"]][row["side"]] = row
    for (book, market), pair in pairs.items():
        (left, _, _), (right, _, _) = MARKETS[market]
        if left not in pair or right not in pair:
            continue
        row = pair[left]
        if row["received_at"] != event["received_at"] or any(
                row[k] != pair[right][k] for k in ("received_at", "provider_time", "source_hash")):
            continue
        price_time = utc(row["provider_time"] or row["received_at"])
        age = (as_of - price_time).total_seconds()
        if price_time <= utc(row["received_at"]) and 0 <= age <= max_age:
            quote = {k: row[k] for k in ("book", "market", "period", "line", "received_at",
                                         "provider_time", "source_hash")}
            quote["age_seconds"] = age
            for side in (left, right):
                quote[f"{side}_odds"] = pair[side]["american_price"]
            yield quote


def replay(con, day, as_of, max_age_seconds=300):
    """A missing event, missing side or failed newer request invalidates old prices."""
    if not math.isfinite(max_age_seconds) or max_age_seconds < 0:
        raise ValueError("max_age_seconds must be finite and non-negative")
    as_of = utc(as_of)
    latest = _latest(con, day, as_of)
    if not latest:
        return []
    # Rank *before* filtering for day to retire the old date of a moved event.
    rows = con.execute("""
        WITH candidates AS (
            SELECT DISTINCT game_id FROM requests JOIN events ON request_id=id
            WHERE day=? AND received_at<=?
        ), revisions AS (
            SELECT e.*, r.day, r.received_at,
                ROW_NUMBER() OVER (PARTITION BY game_id
                    ORDER BY (e.status='final' AND r.received_at>=e.scheduled_tip_utc) DESC,
                             r.received_at DESC, r.id DESC) AS n
            FROM candidates JOIN events e USING(game_id) JOIN requests r ON r.id=e.request_id
            WHERE r.received_at<=?
        )
        SELECT * FROM revisions WHERE (n=1 AND day=?)
            OR (n>1 AND status NOT IN ('scheduled','missing','provider_failure'))
        ORDER BY n DESC, scheduled_tip_utc, game_id
    """, (day.isoformat(), stamp(as_of), stamp(as_of), day.isoformat()))
    result = []
    started = set()
    for event in rows:
        if event["n"] > 1:
            # Older archives retain raw quarter clocks, including at 0–0.
            # Check them before pricing the latest revision of each game.
            if event["status"] in ("final", "invalid_final") or live_status(event["status"]):
                started.add(event["game_id"])
            continue
        item = {key: event[key] for key in ("game_id", "home_id", "away_id", "scheduled_tip_utc",
                                             "status", "home_score", "away_score", "received_at")}
        item.update(home=team_name(item["home_id"]), away=team_name(item["away_id"]), quotes=[])
        # A pre-tip final cannot become usable just because the clock advances.
        # Nor can a reset scoreboard reopen a game we already saw in progress.
        if event["status"] == "final" and event["received_at"] < event["scheduled_tip_utc"]:
            item.update(status="invalid_final", home_score=None, away_score=None)
            reason = "invalid_final"
        elif event["status"] == "final":
            reason = "final"
        elif latest["outcome"] == "provider_failure":
            reason = "provider_failure"
        elif latest["id"] != event["request_id"]:
            reason = "missing"
        elif event["status"] != "scheduled":
            reason = event["status"]
        elif event["game_id"] in started:
            item["status"] = reason = "started"
        elif as_of >= utc(event["scheduled_tip_utc"]):
            reason = "at_or_after_tip"
        elif (as_of - utc(event["received_at"])).total_seconds() > max_age_seconds:
            reason = "stale"
        else:
            item["quotes"] = list(_pairs(con, event, as_of, max_age_seconds))
            reason = None if any(q["market"] == "moneyline" for q in item["quotes"]) else "no_moneyline"
        item["reason"] = reason
        result.append(item)
    return result


def coverage(con, day, as_of, max_age_seconds=300):
    """Score each window at its own cutoff, including missing games in the denominator."""
    as_of = utc(as_of)
    games = replay(con, day, as_of, max_age_seconds)
    latest = _latest(con, day, as_of)
    snapshots = {}
    windows = {}
    books = set()
    complete = set(g["game_id"] for g in games)
    for minutes in WINDOWS:
        counts = {"due": 0, "moneyline": 0, "spread": 0, "total": 0, "three_books": 0}
        by_book = defaultdict(int)
        for game in games:
            gid = game["game_id"]
            cutoff = utc(game["scheduled_tip_utc"]) - timedelta(minutes=minutes)
            if cutoff > as_of:
                complete.discard(gid)
                continue
            counts["due"] += 1
            if cutoff not in snapshots:
                snapshots[cutoff] = {g["game_id"]: g for g in replay(con, day, cutoff, max_age_seconds)}
            past = snapshots[cutoff].get(gid)
            # Do not award a window based on a tip time announced later.
            quotes = past["quotes"] if past and past["scheduled_tip_utc"] == game["scheduled_tip_utc"] else []
            for market in MARKETS:
                counts[market] += any(q["market"] == market for q in quotes)
            money = {q["book"] for q in quotes if q["market"] == "moneyline"}
            for book in money:
                by_book[book] += 1
            books.update(money)
            counts["three_books"] += len(money) >= 3
            if not money:
                complete.discard(gid)
        windows[str(minutes)] = dict(**counts, moneylines_by_book=dict(sorted(by_book.items())))
    pilot = windows["30"]
    return dict(day=day.isoformat(), as_of=stamp(as_of), max_age_seconds=max_age_seconds,
                latest_request=dict(latest) if latest else None, scheduled_games=len(games),
                finals=sum(g["status"] == "final" for g in games),
                complete_games=len(complete), distinct_moneyline_books=sorted(books),
                three_books_fraction_30m=pilot["three_books"] / pilot["due"] if pilot["due"] else None,
                windows=windows)


def pilot(con, day, as_of, max_age_seconds=300):
    """Latest 14 completed bundled slates this season, including days never polled."""
    as_of = utc(as_of)
    fixtures = calendar(day) or {}
    slates = []
    for date in sorted(fixtures, reverse=True):
        if date > day or max(utc(row["date"]) for row in fixtures[date]) > as_of:
            continue
        report = coverage(con, date, as_of, max_age_seconds)
        window = report["windows"]["30"]
        slates.append(dict(day=date.isoformat(), scheduled_games=max(len(fixtures[date]), report["scheduled_games"]),
                           three_books=window["three_books"], collected=bool(report["latest_request"])))
        if len(slates) == 14:
            break
    count = sum(s["scheduled_games"] for s in slates)
    eligible = sum(s["three_books"] for s in slates)
    return dict(as_of=stamp(as_of), through=day.isoformat(), max_age_seconds=max_age_seconds,
                scheduled_games=count, three_books=eligible, slates=slates[::-1],
                three_books_fraction_30m=eligible / count if count else None,
                target_met=len(slates) == 14 and eligible >= math.ceil(.8 * count),
                shortfall_games=max(0, math.ceil(.8 * count) - eligible),
                missing_slates=14 - sum(s["collected"] for s in slates))
