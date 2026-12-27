"""Convert the built-in scoreboard's full-game dictionaries into quote pairs."""
from collections import Counter
from datetime import datetime, timezone
import math
import re

from src.Utils.Data_Validation import valid_result
from src.Utils.Expected_Value import no_vig
from src.forecast.features import valid_total

MAX_PRICE_AGE = 300
_LIVE_STATUSES = ("started", "in-progress", "in progress", "live", "halftime", "half time", "overtime")
_PERIOD = re.compile(r"\b(?:q[1-4]|1st|2nd|3rd|4th|[0-9]*ot)\b")
# side, price field, line field. Preserve the signs of *both* spread lines.
MARKETS = {
    "moneyline": (("home", "home_ml", None), ("away", "away_ml", None)),
    "spread": (("home", "home_spread_odds", "home_spread"),
               ("away", "away_spread_odds", "away_spread")),
    "total": (("over", "over_odds", "total"), ("under", "under_odds", "total")),
}


def utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("An offset-aware timestamp is required")
    return value.astimezone(timezone.utc)


def stamp(value):
    # Fixed precision is important for time comparisons in SQLite.
    return utc(value).isoformat(timespec="microseconds")


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def live_status(status):
    """Recognize a game clock even before either team scores."""
    status = status.strip().lower()
    return status in _LIVE_STATUSES or bool(_PERIOD.search(status))


def event_status(game):
    status = str(game.get("status", "")).strip().lower()
    scores = [_number(game.get(f"{side}_score")) for side in ("home", "away")]
    if re.fullmatch(r"final(?:[ /-]*[0-9]*ot)?|completed|finished", status):
        if (all(x and x.is_integer() and 0 < x < 300 for x in scores)
                and valid_result(sum(scores), scores[0] - scores[1])):
            return "final", int(scores[0]), int(scores[1])
        return "invalid_final", None, None
    if (game.get("live") or live_status(status) or any(scores)
            or any(game.get(f"{side}_score") not in (None, "", 0, "0") for side in ("home", "away"))):
        return "started", None, None
    if (status in {"scheduled", "pre-game", "pregame", "not started", "pre", "upcoming"}
            or re.fullmatch(r"(?:0?[1-9]|1[0-2]):[0-5]\d\s*(am|pm)( et)?", status)):
        status = "scheduled"
    return status or "unknown", None, None


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _book_field(mapping, book, default):
    """Apply the same book identity to prices, suspension flags and clocks."""
    matches = [value for key, value in _mapping(mapping).items()
               if isinstance(key, str) and key.strip().lower() == book.strip().lower()]
    if len(matches) > 1:
        return "ambiguous"
    return matches[0] if matches else default


def provider_time(game, book):
    provider = game.get("provider_time")
    return _book_field(provider, book, None) if isinstance(provider, dict) else provider


def fresh_price(row, now):
    """Recheck both clocks at delivery or recording, after any model latency."""
    observed = utc(row["observed"])
    if not 0 <= (now - observed).total_seconds() <= 120:
        return False
    if row.get("provider_time") is None:
        return True
    provider = utc(row["provider_time"])
    return provider <= observed and (now - provider).total_seconds() <= MAX_PRICE_AGE


def _pair_status(game, book, market, pair):
    # sbrscrape omits unavailable sides. If explicit flags are supplied, a
    # priced but halted pair is still ineligible.
    flags = _mapping(game.get("market_status")).get(market, {})
    if str(_book_field(flags, book, "open")).lower() != "open":
        return "suspended"
    if book.strip().lower() == "consensus" or book.strip().lower().startswith("unknown"):
        return "unverified_book"
    (_, line, price), (_, other_line, other_price) = pair
    try:
        no_vig(price, other_price)
    except (TypeError, ValueError):
        return "invalid_prices"
    if market == "spread" and (line is None or -line != other_line or not (2 * line).is_integer()):
        return "invalid_lines"
    if market == "total" and not valid_total(line):
        return "invalid_lines"
    return "open"


def quote_rows(game, received, event_status, tip):
    for market, sides in MARKETS.items():
        fields = {key: _mapping(game.get(key)) for _, price, line in sides for key in (price, line)}
        books = {book for values in fields.values() for book in values if isinstance(book, str)}
        identities = Counter(key.strip().lower() for key in books)
        for key in sorted(books):
            book = key.strip().lower()
            # Do not combine sides under ambiguous aliases from one payload.
            if not book or identities[book] > 1:
                continue
            pair = [(side, _number(fields[line].get(key)), _number(fields[price].get(key)))
                    for side, price, line in sides]
            status = _pair_status(game, key, market, pair)
            if event_status != "scheduled" or received >= tip:
                status = "closed"
            provider = provider_time(game, key)
            if provider is not None:
                try:
                    provider = stamp(provider)
                    if provider > received:
                        status = "future_timestamp"
                except ValueError:
                    provider, status = None, "invalid_timestamp"
            for side, line, price in pair:
                yield book, market, "full_game", side, line, price, provider, status


def forecast_prices(game, received, tip, max_age_seconds=MAX_PRICE_AGE, *, include_spread=False):
    """Screen scheduled games by the same market rules used for archived quotes."""
    prices, totals, spreads = {}, {}, {}
    for book, market, _, side, line, price, provider, status in quote_rows(
            game, stamp(received), "scheduled", stamp(tip)):
        if provider and (received - utc(provider)).total_seconds() > max_age_seconds:
            continue
        if market == "moneyline" and status == "open":
            prices.setdefault(book, {})[side] = price
        elif market == "spread" and status == "open" and side == "home":
            spreads[book] = line
        # The forecast needs a total line, even when no over/under payouts are
        # quoted. This does not qualify the pair for betting or settlement.
        elif market == "total" and status in {"open", "invalid_prices"} and valid_total(line):
            totals[book] = line
    result = {book: (pair["home"], pair["away"], totals.get(book)) for book, pair in prices.items()}
    if include_spread:
        return {book: (*pair, spreads.get(book)) for book, pair in result.items()}
    return result
