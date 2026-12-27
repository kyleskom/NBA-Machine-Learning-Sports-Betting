"""New York NBA paper checks for one two-sided quote from a single provider."""
import math
import re

from src.Players.identity import team_id
from src.Utils.Expected_Value import no_vig
from .normalize import utc


BOOKS = {
    "draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM",
    "caesars": "Caesars", "fanatics": "Fanatics", "betrivers": "BetRivers",
    "thescorebet": "theScore Bet", "ballybet": "Bally Bet",
}
# A comparison contract, never a default for an unverified feed or book.
MONEYLINE_RULES = {"overtime": True, "void": "refund", "push": "refund"}
_ALIASES = {**{book: book for book in BOOKS}, "dk": "draftkings", "fd": "fanduel",
            "espnbet": "thescorebet"}


def canonical_book(raw):
    """Only listed sportsbook identities. Never infer jurisdiction from a brand."""
    if not isinstance(raw, str):
        return None
    name = re.sub(r"[ _.-]+", "", raw.strip().lower())
    name = name.removesuffix("newyork").removesuffix("ny").removesuffix("sportsbook")
    return _ALIASES.get(name)


def compatible_rules(row):
    """Missing rules are unverified. Explicitly different terms rule out a comparison."""
    rules = row.get("rules")
    return (row.get("overtime", True) is True and
            (rules is None or (rules == MONEYLINE_RULES and rules["overtime"] is True)))


def _freshness(quote, game, board, now):
    """Price changes need not be recent. Require a provider update or confirmation."""
    now, requested, received, tip = map(utc, (now, board.get("requested_at"),
                                             board.get("received_at"), game.get("tip")))
    if not requested <= received <= now < tip:
        return "invalid_window", None
    clocks = {key: utc(quote[key]) for key in ("confirmed_at", "updated_at", "changed_at",
                                               "home_confirmed_at", "away_confirmed_at",
                                               "home_changed_at", "away_changed_at")
              if quote.get(key) is not None}
    if any(t > received for t in clocks.values()):
        return "future_timestamp", None
    sides = [clocks[k] for k in ("home_confirmed_at", "away_confirmed_at") if k in clocks]
    if len(sides) == 1:
        return "incomplete_confirmation", None
    fresh = clocks.get("confirmed_at") or clocks.get("updated_at")
    if sides:
        fresh = min(sides + ([clocks["confirmed_at"]] if "confirmed_at" in clocks else []))
    if fresh is None:
        return "missing_source_time", None
    if "changed_at" in clocks and clocks["changed_at"] > max(sides or [fresh]):
        return "inconsistent_timestamps", None
    for side in ("home", "away"):
        change = clocks.get(side + "_changed_at")
        if change is not None and change > clocks.get(side + "_confirmed_at", fresh):
            return "inconsistent_timestamps", None
    return None, (now - fresh).total_seconds()


def assess(quote, game, board, *, now, max_age_seconds=120, accessible=(), rechecked=False):
    """Return price evidence only. Even eligible means paper-only, never a fill."""
    book = canonical_book(quote.get("book"))
    age = None

    def verdict(reason, status="rejected", comparable=False):
        return dict(book=book, status=status, reason=reason, age_seconds=age, ny_comparable=comparable)

    if not math.isfinite(max_age_seconds) or max_age_seconds < 0:
        raise ValueError("Invalid maximum quote age")
    for row in (board, game, quote):
        if row.get("delayed") or row.get("historical") or row.get("delay_seconds"):
            return verdict("delayed_or_historical")
        if row.get("locked") or row.get("suspended") or row.get("suspended_at") or row.get("live"):
            return verdict("not_open")
    if board.get("provider") not in ("propline", "the_odds_api") or board.get("http_status") != 200:
        return verdict("invalid_source")
    region = str(quote.get("region")).strip().upper()
    if region not in ("NY", "US-NY", "NEW YORK", "US"):
        return verdict("wrong_region")
    if not book or canonical_book(quote.get("provider_book")) != book:
        return verdict("unverified_book")
    if quote.get("product", "sportsbook") != "sportsbook":
        return verdict("wrong_product")
    if quote.get("market") != "moneyline" or quote.get("period") != "full_game":
        return verdict("wrong_market")
    rules = quote.get("rules")
    if not compatible_rules(quote):
        return verdict("rules_mismatch")
    try:
        if not str(game.get("event_id") or "").strip() or team_id(game.get("home")) == team_id(game.get("away")):
            return verdict("invalid_event")
    except ValueError:
        return verdict("invalid_event")
    if (game.get("completed") or
            any(game.get(k) not in ("scheduled", "pregame", None) for k in ("status", "provider_status")) or
            any(game.get(s + "_score") not in (None, 0, "0") for s in ("home", "away"))):
        return verdict("not_pregame")
    if any(quote.get(k) not in ("open", None) for k in ("status", "provider_status")):
        return verdict("not_open")
    try:
        no_vig(quote.get("home_odds"), quote.get("away_odds"))
    except (TypeError, ValueError, OverflowError):
        return verdict("invalid_prices")
    try:
        error, age = _freshness(quote, game, board, now)
    except (TypeError, ValueError, OverflowError):
        return verdict("invalid_timestamp")
    if error:
        return verdict(error)
    if age > max_age_seconds:
        return verdict("stale")
    if game.get("status") is None or quote.get("status") is None:
        return verdict("status_unverified", "reference")
    if region == "US":
        return verdict("us_reference", "reference")
    if rules is None:
        return verdict("rules_unverified", "reference")
    if not isinstance(accessible, (list, tuple, set, frozenset)) or book not in accessible:
        return verdict("no_access", "reference", True)
    if rechecked is not True:
        return verdict("needs_recheck", "reference", True)
    return verdict("verified", "eligible", True)
