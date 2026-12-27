"""Opt-in, single-request NBA moneyline boards for private paper research.

See https://prop-line.com/docs (Timestamps & Data Guarantees) and
https://the-odds-api.com/liveapi/guides/v4/ (GET odds, Notes). A receipt,
a change in price and a bookmaker observation are three different clocks.
"""
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
import re

import requests

from src.Players.identity import team_id
from src.forecast import permissions
from .free_budget import LIMITS, MAX_BYTES
from .normalize import stamp
from .ny_books import canonical_book, compatible_rules

PROVIDERS = ("propline", "the_odds_api")
ENV_KEYS = {"propline": "PROPLINE_API_KEY", "the_odds_api": "THE_ODDS_API_KEY"}
_URLS = {"propline": "https://api.prop-line.com/v1/sports/basketball_nba/odds",
         "the_odds_api": "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"}
# No Caesars on either free plan. Fanatics is paid on The Odds API.
_COMMON = ("draftkings", "fanduel", "betmgm", "betrivers", "ballybet")
BOOKS = {"propline": _COMMON + ("fanatics", "thescorebet"),
         "the_odds_api": _COMMON + ("espnbet",)}
_CACHE = ("x-cache", "cf-cache-status", "cache-status", "x-cache-status")
_HEADERS = {*_CACHE, "age", "date", "last-modified", "cache-control", "retry-after",
            "x-requests-used", "x-requests-remaining", "x-requests-last", "ratelimit-policy",
            "x-propline-missing-markets", "x-daily-used",
            *(f"{p}-{s}" for p in ("x-daily", "ratelimit", "x-ratelimit")
              for s in ("limit", "remaining", "reset"))}


class FeedError(ValueError):
    """Safe to report without disclosing request credentials or response bodies."""

    def __init__(self, message, *, http_status=None, headers=None, bytes_received=0, stop=False):
        super().__init__(message)
        self.http_status = http_status
        self.headers = headers or {}
        self.bytes_received = bytes_received
        self.stop = stop


def _time(row, key):
    return stamp(row[key]) if row.get(key) is not None else None


def _flags(*rows):
    # Never let an explicit stop signal disappear during normalization.
    flags = {key: True for key in ("live", "suspended", "locked", "historical", "delayed")
             if any(row.get(key) for row in rows)}
    flags.setdefault("live", rows[0].get("live"))
    if any(row.get("delay_seconds") for row in rows):
        flags["delayed"] = True
    if any(row.get("suspended_at") is not None for row in rows):
        flags["suspended"] = True
    if any(row.get("closed") or row.get("completed") or row.get("active") is False
           for row in rows):
        flags["locked"] = True
    return flags


def _pair(provider, outcomes, sides):
    """Never infer sides from array order or pair across different markets."""
    pair = {}
    for leg in outcomes:
        if leg.get("point") is not None or leg.get("player_id") is not None:
            return {}
        hint = leg.get("side")
        try:
            side = sides.get(team_id(leg.get("name")))
        except ValueError:
            # PropLine can label a team differently on a book's own board.
            side = hint if provider == "propline" else None
        if side not in ("home", "away") or side in pair or hint not in (None, side):
            return {}
        pair[side] = leg
    return pair


def _region(provider, key, rows):
    # Neither contract verifies a NY skin, even if an unexpected field says NY.
    default = {"betmgm": "NJ", "thescorebet": "ON"}.get(key, "US") if provider == "propline" else "US"
    for row in rows:
        for field in ("region", "jurisdiction", "state", "state_code"):
            if row.get(field):
                value = str(row[field]).strip().upper()
                if value not in ("US", "US2", "NY", "US-NY", "NEW YORK"):
                    return value
    return default


def _moneyline(event, book, market):
    """Exclude conflicting contracts before grouping the full-game prices by book."""
    if (market["key"] != "h2h" or market.get("period") is not None or
            market.get("team") is not None or market.get("line_type") not in (None, "main")):
        return False
    if any(leg.get("period") is not None for leg in market["outcomes"]):
        return False
    return all(row.get("product", "sportsbook") == "sportsbook" and compatible_rules(row)
               for row in (event, book, market, *market["outcomes"]))


def _quote(provider, event, book, market, sides):
    key = book["key"]
    prop = provider == "propline"
    pair = _pair(provider, market["outcomes"], sides)
    region = _region(provider, key, (event, book, market, *pair.values()))
    updated = _time(market, "last_update")
    suspended = _time(market, "suspended_at")
    quote = dict(book=canonical_book(key), provider_book=key, region=region, rules=None,
                 market="moneyline", period="full_game", updated_at=updated,
                 bookmaker_updated_at=_time(book, "last_update"), suspended_at=suspended,
                 book_event_id=book.get("book_event_id" if prop else "sid"),
                 book_status=book.get("status"), book_live=book.get("live"),
                 pregame_only=book.get("pregame_only"), provider_status=market.get("status"),
                 **_flags(book, market, *pair.values()))
    if "overtime" in market:
        quote["overtime"] = market["overtime"]
    observed, changes = [], []
    for side in ("home", "away"):
        leg = pair.get(side, {})
        price = leg.get("price")
        whole = type(price) is int or (type(price) is float and price.is_integer())
        quote[f"{side}_odds"] = int(price) if whole else None
        quote[f"{side}_book_outcome_id"] = leg.get("book_outcome_id" if prop else "sid")
        quote[f"{side}_outcome_id"] = leg.get("outcome_id")
        quote[f"{side}_book_updated_at"] = _time(leg, "book_updated_at")
        seen, changed = _time(leg, "last_seen_at"), _time(leg, "last_change_at")
        quote[f"{side}_confirmed_at"] = seen
        quote[f"{side}_changed_at"] = changed
        observed.append(seen)
        changes.append(changed)
    # The Odds API confirms at market level. Its bookmaker time is deprecated.
    quote["confirmed_at"] = min(observed) if all(observed) else None
    if not prop:
        quote["confirmed_at"] = updated
    quote["changed_at"] = max(changes) if all(changes) else None
    status = None
    if suspended or quote.get("suspended"):
        status = "suspended"
    elif quote.get("locked"):
        status = "closed"
    elif book.get("pregame_only"):
        status = "frozen"
    elif quote.get("live"):
        status = "live"
    elif any(row.get("status") not in (None, "open") for row in (book, market, *pair.values())):
        status = "closed"
    elif len(pair) != 2:
        status = "invalid_pair"
    elif prop and updated and any(t and t < updated for t in observed):
        # The book stopped sending at least one leg, even if the old price remains.
        status = "unavailable"
    elif prop and updated and any(t and t > updated for t in observed):
        status = "invalid_timestamp"
    elif prop and "suspended_at" in market and updated and observed == [updated, updated]:
        status = "open"
    quote["status"] = status
    return quote


def _game(provider, event):
    if event["sport_key"] != "basketball_nba" or event.get("is_outright"):
        raise ValueError
    home, away = event["home_team"], event["away_team"]
    sides = {team_id(home): "home", team_id(away): "away"}
    if len(sides) != 2 or not isinstance(event["id"], str) or not event["id"].strip():
        raise ValueError
    if provider == "propline":
        for team, side in sides.items():
            if event.get(side + "_team_id") not in (None, f"nba:{team}"):
                raise ValueError
    live = event.get("live")
    status = "live" if live is True else "pregame" if live is False else None
    if event.get("completed") is True:
        status = "final"
    elif event.get("status") in ("final", "live", "closed", "suspended", "postponed", "cancelled"):
        status = event["status"]
    elif event.get("status") not in (None, "scheduled", "pregame"):
        status = "unavailable"
    elif live is None and event.get("status") in ("scheduled", "pregame"):
        status = "pregame"
    elif any(event.get(side + "_score") not in (None, 0, "0") for side in ("home", "away")):
        status = "live"
    quotes = []
    for book in event["bookmakers"]:
        if book["key"] not in BOOKS[provider]:
            continue
        for market in book["markets"]:
            if _moneyline(event, book, market):
                quotes.append(_quote(provider, event, book, market, sides))
    return dict(event_id=event["id"], home=home, away=away, tip=_time(event, "commence_time"),
                quotes=quotes, status=status, provider_status=event.get("status"),
                completed=event.get("completed"), home_score=event.get("home_score"),
                away_score=event.get("away_score"),
                updated_at=_time(event, "last_update"),
                merged_from_event_ids=event.get("merged_from_event_ids"),
                **_flags(event))


def parse(provider, payload):
    """Normalize a decoded bulk response. Preserve missing evidence as unknown."""
    try:
        if provider not in PROVIDERS or not isinstance(payload, list):
            raise ValueError
        games = [_game(provider, event) for event in payload]
        if len({game["event_id"] for game in games}) != len(games):
            raise ValueError
        return games
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        raise FeedError("Invalid NBA moneyline board") from None


def _body(response, metadata):
    # Read below requests' transparent decompression to measure billed bytes.
    raw = response.raw.read(MAX_BYTES + 1, decode_content=False)
    metadata["bytes_received"] = len(raw)
    if len(raw) > MAX_BYTES:
        raise ValueError
    encoding = response.headers.get("Content-Encoding", "identity").lower()
    if encoding == "gzip":
        with gzip.GzipFile(fileobj=BytesIO(raw)) as gz:
            raw = gz.read(MAX_BYTES + 1)
    elif encoding != "identity":
        raise ValueError
    if len(raw) > MAX_BYTES:
        raise ValueError
    return raw


def free_tier(provider, headers):
    """Require affirmative, consistent free-tier quota evidence on every success."""
    def count(name):
        value = headers.get(name, "")
        return int(value.split(".")[0]) if re.fullmatch(r"[0-9]{1,4}(?:\.0+)?", value) else -1

    limit = LIMITS[provider]
    if provider == "the_odds_api":
        used, left, last = (count("x-requests-" + k) for k in ("used", "remaining", "last"))
        return last in (0, 1) and last <= used and left >= 0 and used + left == limit
    prefixes = ("x-daily", "ratelimit", "x-ratelimit")
    caps = {count(p + "-limit") for p in prefixes if p + "-limit" in headers}
    balances = {count(p + "-remaining") for p in prefixes if p + "-remaining" in headers}
    if caps != {limit} or len(balances) != 1:
        return False
    left = balances.pop()
    return 0 <= left <= limit and ("x-daily-used" not in headers or
                                   count("x-daily-used") + left == limit)


def fetch(provider, *, reservation, opt_in=False, http_get=None, clock=None):
    """Spend one pre-reserved poll. The caller owns free_budget.reserve/reconcile."""
    if opt_in is not True or provider not in PROVIDERS:
        raise FeedError("Explicit free provider opt-in required")
    if type(reservation) is not int or reservation <= 0:
        raise FeedError("Reserve a free poll before fetching")
    sources = permissions.load()
    for use in ("archive", "paper"):
        permissions.require_free(sources, [provider], use)
    key = os.getenv(ENV_KEYS[provider])
    if not key or not key.strip():
        raise FeedError(f"Missing {ENV_KEYS[provider]}")
    clock = clock or (lambda: datetime.now(timezone.utc))
    params = dict(markets="h2h", bookmakers=",".join(BOOKS[provider]))
    if provider == "propline":
        params.update(includeBookIds="true")  # American prices by default
    else:
        params.update(includeSids="true", dateFormat="iso", oddsFormat="american")
    # A transport failure may still consume bandwidth. Hold the whole reservation.
    metadata = dict(http_status=None, headers={}, bytes_received=MAX_BYTES)
    error = "Free board request failed"
    stop = False
    requested = stamp(clock())
    try:
        # A new session uses requests' default zero retries and no implicit .netrc.
        with requests.Session() as session:
            session.trust_env = False
            get = http_get or session.get
            with get(_URLS[provider], params=params, timeout=(3, 10), allow_redirects=False,
                     stream=True, headers={"X-API-Key": key, "Accept-Encoding": "gzip"}) as response:
                status = metadata["http_status"] = response.status_code
                stop = status in (401, 403, 429)
                headers = metadata["headers"] = {k.lower(): v for k, v in response.headers.items()
                                                if k.lower() in _HEADERS and key not in v}
                error = "Invalid or oversized free board response"
                if status != 200:
                    error = f"Free board HTTP {status}"
                elif not free_tier(provider, headers):
                    error, stop = "Cannot verify free account tier", True
                body = _body(response, metadata)
                received = stamp(clock())
        if status == 200 and not stop and key.encode() not in body and received >= requested:
            games = parse(provider, json.loads(body))
            # A quoted JSON escape must not evade the credential check. Also
            # reject non-finite values before the durable JSON write.
            if key in json.dumps(games, ensure_ascii=False, allow_nan=False):
                raise ValueError
            cache = next((headers[k] for k in _CACHE if k in headers), None)
            return dict(provider=provider, requested_at=requested, received_at=received,
                        games=games, cache_status=cache, sha256=sha256(body).hexdigest(), **metadata)
    except Exception:
        # Never expose a provider body, request headers, URL or transport exception.
        pass
    raise FeedError(error, stop=stop, **metadata)
