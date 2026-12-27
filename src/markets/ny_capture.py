"""Local-only NBA board receipts, independent rechecks and time-bounded NY replay."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

from src.forecast import EASTERN, ROOT
from src.forecast.pilot import LENGTH, TARGET as COVERAGE_TARGET
from src.Players.identity import team_id
from . import store
from .normalize import stamp, utc
from .ny_books import BOOKS, assess, canonical_book

DB_PATH = ROOT / "Data/ny_prices.sqlite"
TARGET = "draftkings"
MAX_AGE = 120
DELAY = 30


def connect(path=DB_PATH):
    if str(path) != ":memory:" and not Path(path).exists():
        Path(path).touch(mode=0o600, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS slates(day TEXT PRIMARY KEY, fixtures TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS blocked(provider TEXT PRIMARY KEY, at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS polls(
            id INTEGER PRIMARY KEY, day TEXT NOT NULL REFERENCES slates(day), provider TEXT NOT NULL,
            requested TEXT NOT NULL, received TEXT NOT NULL, purpose TEXT NOT NULL,
            error TEXT, elapsed_ms INTEGER, clock_offset REAL, receipt TEXT NOT NULL,
            UNIQUE(day,provider,received));
        CREATE INDEX IF NOT EXISTS replay_polls ON polls(day,received,provider);
        CREATE TABLE IF NOT EXISTS notices(
            day TEXT, event TEXT, at TEXT, kind TEXT, detail TEXT NOT NULL,
            PRIMARY KEY(day,event,at,kind));
    """)
    return db


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fixtures(day):
    scheduled = store.schedule(day)
    if scheduled is None:
        raise ValueError(f"No local schedule for {day}")
    return [dict(home=g["home_team"], away=g["away_team"], tip=g["date"],
                 event=str(g["match_id"])) for g in scheduled]


def slate(db, day):
    if db is not None:
        row = db.execute("SELECT fixtures FROM slates WHERE day=?", (str(day),)).fetchone()
        if row:
            return json.loads(row[0])
    return fixtures(day)


def _pair(game):
    return team_id(game["home"]), team_id(game["away"])


def _find_games(games, scheduled):
    """A whole-board delivery replaces the previous observation, including omissions."""
    by_pair = defaultdict(list)
    for game in games:
        try:
            by_pair[_pair(game)].append(game)
        except (ValueError, KeyError):
            continue
    for fixture in scheduled:
        try:
            pair = _pair(fixture)
        except ValueError:
            yield fixture, {}, "unresolved_fixture"
            continue
        matches = by_pair[pair]
        exact = [g for g in matches if g.get("tip") and utc(g["tip"]) == utc(fixture["tip"])]
        if exact:
            matches = exact
        game = matches[0] if len(matches) == 1 else {}
        reason = None
        if not matches:
            reason = "sides_reversed" if by_pair[pair[::-1]] else "missing_event"
        elif len(matches) > 1:
            reason = "ambiguous_event"
        elif not game.get("tip") or utc(game["tip"]) != utc(fixture["tip"]):
            reason = "tip_changed"
        elif (game.get("live") or game.get("completed") or
              any(game.get(k) not in ("scheduled", "pregame", None) for k in ("status", "provider_status")) or
              any(game.get(side + "_score") not in (None, 0, "0") for side in ("home", "away"))):
            reason = "not_pregame"
        elif game.get("locked") or game.get("suspended"):
            reason = "not_open"
        yield fixture, game, reason


def _offset(board):
    """HTTP Date has one-second precision and may come from an intermediary."""
    try:
        server = utc(parsedate_to_datetime(board["headers"]["date"]))
        start, end = utc(board["requested_at"]), utc(board["received_at"])
        return round((server - (start + (end - start) / 2)).total_seconds(), 3)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _evidence(quote, game, board, prior):
    now = utc(board["received_at"])
    check = assess(quote, game, board, now=now, accessible=board["access"])
    # Only successive full observations of this exact pair can confirm it.
    # A new HTTP response or a change on a different game is insufficient.
    key = [game.get("event_id"), check["book"], quote.get("region"), quote.get("rules"), board["access"],
           quote.get("period"), quote.get("book_event_id"), quote.get("home_book_outcome_id"),
           quote.get("away_book_outcome_id"), quote.get("home_outcome_id"), quote.get("away_outcome_id")]
    prices = [quote.get("home_odds"), quote.get("away_odds")]
    result = dict(change="displayed", rechecked=False)
    if check["status"] == "rejected":
        return dict(change="withdrawn", rechecked=False, reason=check["reason"])
    if prior and prior.get("identity") == key:
        result["change"] = "unchanged" if prices == prior["prices"] else "changed"
    result.update(identity=key, prices=prices, comparable=check["ny_comparable"])
    if check["reason"] not in ("needs_recheck", "us_reference", "no_access") or not quote.get("confirmed_at"):
        return result
    source = min(utc(quote[k]) for k in ("confirmed_at", "home_confirmed_at", "away_confirmed_at")
                 if quote.get(k))
    anchor = prior.get("anchor") if prior and prior.get("identity") == key else None
    if anchor and source >= utc(anchor["source"]):
        elapsed = (now - utc(anchor["displayed"])).total_seconds()
        moved_back = prices == anchor["prices"] and any(
            quote.get(k) and utc(quote[k]) > utc(anchor["displayed"])
            for k in ("changed_at", "home_changed_at", "away_changed_at"))
        if elapsed <= MAX_AGE and not moved_back:
            if (source - utc(anchor["displayed"])).total_seconds() < DELAY:
                if prices == anchor["prices"]:
                    # A repeated delivery neither creates nor revokes a fresh confirmation.
                    return dict(result, anchor=anchor, rechecked=prior["rechecked"])
            else:
                # Finalize the FIRST qualifying recheck, even for a worse price.
                result["check"] = dict(anchor, received=stamp(now), confirmed=stamp(source),
                                       observed_prices=prices, same_price=prices == anchor["prices"])
                result["rechecked"] = check["reason"] == "needs_recheck" and prices == anchor["prices"]
    return dict(result, anchor=dict(displayed=stamp(now), prices=prices, source=stamp(source)))


def _superseded(guards, sequence, book, offer):
    """A later suspension, event correction or contradictory NY pair breaks continuity."""
    if guards.get("started"):
        return "not_pregame"
    for key in ("*", book):
        stop = guards.get(key)
        if stop and sequence < stop["sequence"]:
            return stop["reason"]
    change = guards.get("ny", {}).get(book)
    if offer.get("comparable") and change and sequence < change["sequence"]:
        return "superseded"
    return None


def record(db, day, board, *, purpose="board", access=(TARGET,), scheduled=None):
    """Append an authenticated adapter's normalized receipt to a separate database."""
    access = sorted({canonical_book(b) or "" for b in access})
    if "" in access:
        raise ValueError("Unknown NY sportsbook")
    source = board["provider"]
    start, now = utc(board["requested_at"]), utc(board["received_at"])
    if start > now or start.astimezone(EASTERN).date() != day:
        raise ValueError("Invalid poll window")
    headers = board.get("headers", {})
    error = board.get("error")
    cache = " ".join(str(headers.get(k, "")) for k in
                     ("x-cache", "cf-cache-status", "cache-status", "x-cache-status")).lower()
    if headers.get("age", "0") not in ("0", 0) or any(flag in cache for flag in ("hit", "stale")):
        error = "cached_response"
    if board.get("http_status") != 200:
        error = error or "provider_failure"
    if not board.get("games"):
        error = error or "empty_board"
    payload = dict(board, access=access, error=error, received_at=stamp(now), requested_at=stamp(start))
    payload.pop("games", None)
    with db:
        db.execute("BEGIN IMMEDIATE")
        events = slate(db, day) if scheduled is None else scheduled
        db.execute("INSERT OR IGNORE INTO slates VALUES (?,?)", (str(day), encode(events)))
        if events != slate(db, day):
            raise ValueError("Cannot replace a frozen slate")
        # Carry the last interruption forward across providers, even if a later
        # response omits the book. Earlier receipts are never edited.
        latest = db.execute("""SELECT receipt FROM polls WHERE day=? ORDER BY id DESC LIMIT 1""",
                            (str(day),)).fetchone()
        prior_board = json.loads(latest[0]) if latest else {}
        last = db.execute("""SELECT receipt FROM polls WHERE day=? AND provider=?
                             ORDER BY id DESC LIMIT 1""", (str(day), source)).fetchone()
        previous = json.loads(last[0]) if last else {}
        if prior_board.get("received_at", "") > stamp(now):
            raise ValueError("Out-of-order receipt")
        if previous.get("received_at") == stamp(now):
            if (board.get("sha256") and previous.get("sha256") == board["sha256"]
                    and previous["access"] == access and previous["error"] == error):
                return False
            raise ValueError("Conflicting receipt")
        sequence = payload["sequence"] = prior_board.get("sequence", 0) + 1
        payload["events"] = {}
        for fixture, game, reason in _find_games(board.get("games", []), events):
            event = fixture["event"]
            prior = previous.get("events", {}).get(event, {})
            guards = prior_board.get("events", {}).get(event, {}).get("guards", {})
            quotes = game.get("quotes", [])
            grouped = defaultdict(list)
            for q in quotes:
                book = canonical_book(q.get("book"))
                if book:
                    grouped[book].append(q)
            current = dict(game={k: v for k, v in game.items() if k != "quotes"},
                           error=error or reason, offers={}, guards=guards)
            payload["events"][event] = current
            if not error and reason in ("not_open", "not_pregame", "tip_changed", "sides_reversed"):
                guards["*"] = dict(sequence=sequence, reason=reason)
                if reason == "not_pregame" and (game.get("live") or game.get("completed") or
                        game.get("status") in ("live", "final") or
                        any(game.get(s + "_score") not in (None, 0, "0") for s in ("home", "away"))):
                    guards["started"] = True
            if current["error"]:
                current["rejected_quotes"] = quotes
                continue
            for book, pairs in grouped.items():
                if len(pairs) != 1:
                    current["offers"][book] = dict(error="ambiguous_book", rejected_quotes=pairs)
                    continue
                old = prior.get("offers", {}).get(book)
                if old and _superseded(guards, previous["sequence"], book, old):
                    old = None
                trace = _evidence(pairs[0], game, payload, old)
                if trace.get("reason") == "not_open":
                    guards[book] = dict(sequence=sequence, reason="not_open")
                if trace.get("comparable"):
                    seen = guards.setdefault("ny", {})
                    if seen.get(book, {}).get("prices") != trace["prices"] or access != prior_board.get("access"):
                        seen[book] = dict(sequence=sequence, prices=trace["prices"])
                current["offers"][book] = dict(trace, quote=pairs[0])
        elapsed = round((now - start).total_seconds() * 1000)
        db.execute("""INSERT INTO polls(day,provider,requested,received,purpose,error,elapsed_ms,clock_offset,receipt)
                      VALUES (?,?,?,?,?,?,?,?,?)""",
                   (str(day), source, stamp(start), stamp(now), purpose, error, elapsed, _offset(board), encode(payload)))
    return True


def _missing(reason, provider=None):
    return dict(status="missing", reason=reason, provider=provider, region=None, home_odds=None,
                away_odds=None, age_seconds=None, ny_comparable=False)


def _offers(board, event, now, guards):
    entry = board["events"][event]
    game = entry["game"]
    for book in BOOKS:
        offer = entry["offers"].get(book, {})
        q = offer.get("quote")
        reason = _superseded(guards, board["sequence"], book, offer)
        if reason and not entry["error"]:
            yield book, dict(_missing(reason, board["provider"]), received_at=board["received_at"])
            continue
        if not q:
            yield book, dict(_missing(entry["error"] or offer.get("error", "not_listed"), board["provider"]),
                             received_at=board["received_at"])
            continue
        check = assess(q, game, board, now=now, accessible=board["access"], rechecked=offer["rechecked"])
        yield book, dict(check, provider=board["provider"], region=q.get("region"),
                         home_odds=q.get("home_odds"), away_odds=q.get("away_odds"),
                         updated_at=q.get("updated_at"), confirmed_at=q.get("confirmed_at"),
                         changed_at=q.get("changed_at"), received_at=board["received_at"],
                         change=offer["change"], recheck=offer.get("check"))


def _best(options):
    """One canonical book per game. Never select by payout or combine two providers' sides."""
    if not options:
        return _missing("no_observation")
    def rank(q):
        return (q["status"] == "eligible", q["ny_comparable"], q["status"] == "reference",
                q["reason"] != "status_unverified", q["status"] == "rejected", q.get("received_at", ""))
    return max(reversed(options), key=rank)


def _overlap(options):
    """Compare both US displays, including unverified status, without promoting either."""
    if len(options) != 2 or not all(q["region"] == "US" and q["status"] == "reference" for q in options):
        return None
    first, second = options
    return "agree" if all(first[k] == second[k] for k in ("home_odds", "away_odds")) else "disagree"


def replay(db, day, now):
    now = utc(now)
    events = slate(db, day)
    boards = []
    if db is not None:
        result = db.execute("""SELECT receipt FROM polls WHERE id IN (
            SELECT MAX(id) FROM polls WHERE day=? AND received<=? GROUP BY provider) ORDER BY received,id""",
                            (str(day), stamp(now)))
        boards = [json.loads(row[0]) for row in result]
    issues = [f"{b['provider']} · {b['error']}" for b in boards if b["error"]]
    games = []
    for fixture in events:
        candidates = defaultdict(list)
        for board in boards:
            guards = boards[-1]["events"][fixture["event"]]["guards"]
            for key, quote in _offers(board, fixture["event"], now, guards):
                candidates[key].append(quote)
        books = {key: _best(candidates[key]) for key in BOOKS}
        overlap = {key: value for key in BOOKS if (value := _overlap(candidates[key]))}
        observed = [k for k, q in books.items() if q["status"] in ("reference", "eligible")
                    and q["reason"] != "status_unverified"]
        peers = [k for k, q in books.items() if k != TARGET and q["ny_comparable"]]
        target = books[TARGET]
        games.append(dict(fixture, books=books, observed=observed, peer_count=len(peers), us_overlap=overlap,
                          target_plus_three=target["reason"] in ("needs_recheck", "verified") and len(peers) >= 3,
                          reason=target["reason"], decision="PASS"))
    return dict(day=str(day), as_of=stamp(now), games=games,
                issues=issues if boards else ["No provider observations for this slate"])


def local_board(day, now, path=DB_PATH):
    """No collection, migrations or file creation during web and CLI reads."""
    if not Path(path).is_file():
        return replay(None, day, now)
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return replay(db, day, now)


def diagnostics(db, day, as_of):
    """Separate successful HTTP polls from actual provider-side observations and changes."""
    if db is None:
        return {}
    counts, latencies, offsets = defaultdict(Counter), defaultdict(list), defaultdict(list)
    for source, error, ms, offset, data in db.execute("""
        SELECT provider,error,elapsed_ms,clock_offset,receipt FROM polls
        WHERE day=? AND received<=? ORDER BY received""", (str(day), stamp(as_of))):
        total = counts[source]
        total["polls"] += 1
        if error:
            total[error] += 1
            continue
        latencies[source].append(ms)
        if offset is not None:
            offsets[source].append(abs(offset))
        total["successful"] += 1
        for entry in json.loads(data)["events"].values():
            for offer in entry["offers"].values():
                total[offer.get("change", "ambiguous")] += 1
                if "check" in offer:
                    total["rechecks"] += 1
                    total["same_price"] += offer["check"]["same_price"]
    results = {}
    for source, total in counts.items():
        samples = sorted(latencies[source])
        results[source] = dict(total, median_ms=median(samples) if samples else None,
                               p95_ms=samples[math.ceil(.95 * len(samples)) - 1] if samples else None,
                               max_server_offset_seconds=max(offsets[source], default=None))
    return results


def coverage(db, day, as_of):
    """Retain the full schedule denominator even when no feed ran. Never backfill a cutoff."""
    events = slate(db, day)
    summary = Counter(scheduled=len(events), due=0, three_books=0, draftkings_ny=0,
                      target_plus_three=0, rechecked=0, benchmark=0)
    reasons, books, overlap = Counter(), Counter(), Counter(agree=0, disagree=0)
    details = []
    for tip in sorted({utc(e["tip"]) for e in events}):
        cutoff = tip - timedelta(minutes=30)
        if cutoff > utc(as_of):
            continue
        review = replay(db, day, cutoff)
        close = tip - timedelta(minutes=2)
        late = {g["event"]: g for g in replay(db, day, close)["games"]} if close <= utc(as_of) else {}
        for game in review["games"]:
            if utc(game["tip"]) != tip:
                continue
            summary["due"] += 1
            summary["three_books"] += len(game["observed"]) >= 3
            summary["target_plus_three"] += game["target_plus_three"]
            target = game["books"][TARGET]
            summary["draftkings_ny"] += target["ny_comparable"]
            summary["rechecked"] += target["status"] == "eligible"
            summary["benchmark"] += target["ny_comparable"] and bool(
                late.get(game["event"], {}).get("books", {}).get(TARGET, {}).get("ny_comparable"))
            reasons.update(q["reason"] for q in game["books"].values())
            books.update(game["observed"])
            overlap.update(game["us_overlap"].values())
            details.append(dict(event=game["event"], tip=game["tip"], observed=game["observed"],
                                reason=game["reason"], peer_count=game["peer_count"], us_overlap=game["us_overlap"]))
    required = math.ceil(COVERAGE_TARGET * len(events))
    complete = bool(events) and summary["due"] == len(events)
    return dict(day=str(day), as_of=stamp(as_of), counts=dict(summary), books=dict(books),
                providers=diagnostics(db, day, as_of), us_overlap=dict(overlap),
                reasons=dict(reasons), required=required, target_met=summary["three_books"] >= required
                if complete else None, games=details, real_money="PASS")


def window(db, day, as_of):
    """The same schedule denominator as the pilot, using only this collector's ledger."""
    calendar = dict(store.calendar(day) or {})
    if db is not None:
        # A CSV refresh must not drop an already frozen slate or add games to an empty one.
        end = date(day.year + int(day.month >= 7), 7, 1)
        for key, events in db.execute("SELECT day,fixtures FROM slates WHERE day>=? AND day<?",
                                      (str(day), str(end))):
            calendar[date.fromisoformat(key)] = json.loads(events)
    days = sorted(d for d, games in calendar.items() if games and d >= day)[:LENGTH]
    if len(days) != LENGTH:
        raise ValueError(f"Need {LENGTH} scheduled slates remaining in this season")
    counts, books, reasons, overlap = Counter(), Counter(), Counter(), Counter()
    slates = []
    for slate_day in days:
        report = coverage(db, slate_day, as_of)
        counts.update(report["counts"])
        books.update(report["books"])
        reasons.update(report["reasons"])
        overlap.update(report["us_overlap"])
        slates.append(dict(day=str(slate_day), **report["counts"]))
    required = math.ceil(COVERAGE_TARGET * counts["scheduled"])
    return dict(as_of=stamp(as_of), slates=slates, counts=dict(counts), books=dict(books),
                reasons=dict(reasons), us_overlap=dict(overlap), required=required,
                target_met=(counts["three_books"] >= required if counts["due"] == counts["scheduled"]
                            else None), real_money="PASS")
