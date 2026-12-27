"""Pregame moneyline features and a separate two-minute closing-price audit."""
from contextlib import closing
from datetime import timedelta
from pathlib import Path
import sqlite3
from statistics import median, pstdev

import pandas as pd

from src.Players.reports import availability_as_of
from src.Players.store import DB_PATH as PLAYER_PATH
from src.Utils.Expected_Value import edge
from .movement import _as_of, _observations, _value
from .normalize import stamp, utc
from .replay import WINDOWS, replay
from .store import DB_PATH

COLUMNS = [
    "consensus_fair_probability", "consensus_books", "sportsbook_disagreement",
    "cross_book_dispersion", "quote_age_seconds", "line_movement_velocity",
    "velocity_books", "market_volatility", "volatility_books",
    "injury_price_reaction", "reaction_books",
]
CLOSING = ["close_probability", "close_books", "clv_home", "clv_away"]


def _money(game):
    return (q for q in game["quotes"] if q["market"] == "moneyline")


def _time(quote):
    return utc(quote["provider_time"] or quote["received_at"])


def _changes(path, day, as_of, games):
    """Use only observed status revisions, never retrospective report imports."""
    if not path or not Path(path).is_file():
        return {}
    # A revision list is slate-wide. Use any future tip with a current pair.
    tip = next((g["scheduled_tip_utc"] for g in games if any(_money(g))), None)
    if tip is None:
        return {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        changes = availability_as_of(con, day.isoformat(), as_of, tip)["changes"]
    latest = {}
    for change in changes:
        if change["kind"] != "injuries" or "UNKNOWN" in (change["status"], change["previous"]):
            continue
        effective, fetched = utc(change["effective_at"]), utc(change["fetched_at"])
        latest[change["team_id"]] = (effective, max(effective, fetched))
    return latest


def _features(game, history, changes):
    result = dict.fromkeys(COLUMNS, 0.)
    quotes = list(_money(game))
    if not quotes:
        return result
    fair = [_value(q) for q in quotes]
    result.update(consensus_fair_probability=median(fair), consensus_books=len(fair),
                  sportsbook_disagreement=max(fair) - min(fair), cross_book_dispersion=pstdev(fair),
                  quote_age_seconds=median(q["age_seconds"] for q in quotes))
    changes = [changes[k] for k in (game["home_id"], game["away_id"]) if k in changes]
    velocities, volatilities, reactions = [], [], []
    for quote, p in zip(quotes, fair):
        key = (game["game_id"], game["scheduled_tip_utc"], "moneyline", quote["book"])
        series = []
        for earlier in history.get(key, ()):
            if not series or _time(earlier) > _time(series[-1]):
                series.append(earlier)
        if not series or _time(quote) <= _time(series[-1]):
            continue  # The latest quote was cached or the clock regressed.
        increments = [_value(b) - _value(a) for a, b in zip(series, series[1:] + [quote])]
        hours = (_time(quote) - _time(series[-1])).total_seconds() / 3600
        velocities.append(increments[-1] / hours)
        if len(increments) >= 2:
            volatilities.append(pstdev(increments))
        if changes:
            effective, observed = max(changes)
            # Both quote times must bracket the report closely. A status
            # revision coinciding with a price move does not establish cause.
            before = next((q for q in reversed(series) if utc(q["received_at"]) < effective), None)
            if (before and observed < _time(quote)
                    and _time(quote) - _time(before) <= timedelta(minutes=30)):
                reactions.append(p - _value(before))
    for name, books, values in (("line_movement_velocity", "velocity_books", velocities),
                                ("market_volatility", "volatility_books", volatilities),
                                ("injury_price_reaction", "reaction_books", reactions)):
        if values:
            result[name] = median(values)
            result[books] = len(values)
    return result


def intelligence(con, day, as_of, max_age_seconds=300, players_path=PLAYER_PATH):
    """Median same-book probability change per hour and dispersion of successive changes."""
    games, requests, history = _observations(con, day, as_of, max_age_seconds)
    changes = _changes(players_path, day, as_of, games)
    for game in games:
        game["features"] = _features(game, history, changes)
    return dict(day=day.isoformat(), as_of=stamp(as_of), requests=requests, games=games)


def build_intelligence(rows, path=DB_PATH, players_path=PLAYER_PATH):
    """As in build_movement, zero book counts mark unavailable features."""
    def view(con, day, cutoff):
        return intelligence(con, day, cutoff, players_path=players_path)["games"]

    result = pd.DataFrame(0., index=rows.index, columns=COLUMNS)
    for i, _, game in _as_of(rows, path, view):
        result.iloc[i] = [game["features"][col] for col in COLUMNS]
    return result


def _benchmark(game, closing, cutoff):
    """Both receipts and price clocks must advance after the paper decision."""
    later = closing.get(game["game_id"])
    if later and later["scheduled_tip_utc"] == game["scheduled_tip_utc"]:
        quotes = [q for q in _money(later) if _time(q) > utc(cutoff)]
        if len(quotes) >= 3:
            return dict(close_probability=median(map(_value, quotes)), close_books=len(quotes),
                        quotes=quotes)


def close_benchmark(con, day, game_id, tip, cutoff, as_of, max_age_seconds=300):
    """Grade a logged decision only after the fixed T-2 proxy becomes observable."""
    reference = utc(tip) - timedelta(minutes=WINDOWS[-1])
    if not utc(cutoff) < reference <= utc(as_of):
        return None
    games = {g["game_id"]: g for g in replay(con, day, reference, max_age_seconds)}
    benchmark = _benchmark(dict(game_id=game_id, scheduled_tip_utc=stamp(tip)), games, cutoff)
    return dict(benchmark, reference_at=stamp(reference)) if benchmark else None


def _prices(quote, benchmark):
    p, count = benchmark["close_probability"], benchmark["close_books"]
    return [p, count, edge(p, quote["home_odds"]), edge(1 - p, quote["away_odds"])]


def clv(con, day, as_of, max_age_seconds=300):
    """Audit every earlier scheduled observation against the two-minute reference."""
    boards = {}

    def board(cutoff):
        if cutoff not in boards:
            boards[cutoff] = {g["game_id"]: g for g in replay(con, day, cutoff, max_age_seconds)}
        return boards[cutoff]

    games = []
    for game in replay(con, day, as_of, max_age_seconds):
        tip = game["scheduled_tip_utc"]
        close = utc(tip) - timedelta(minutes=WINDOWS[-1])
        item = dict(game_id=game["game_id"], home=game["home"], away=game["away"],
                    scheduled_tip_utc=tip, reference_at=stamp(close),
                    due=close <= utc(as_of), offers=[], closing_quotes=[])
        games.append(item)
        if not item["due"]:
            continue
        later = board(close).get(game["game_id"])
        if later and later["scheduled_tip_utc"] == tip:
            item["closing_quotes"] = list(_money(later))
        for minutes in WINDOWS[:-1]:
            cutoff = utc(tip) - timedelta(minutes=minutes)
            earlier = board(cutoff).get(game["game_id"])
            if not earlier or earlier["scheduled_tip_utc"] != tip:
                continue
            benchmark = _benchmark(earlier, board(close), cutoff)
            for quote in _money(earlier):
                values = _prices(quote, benchmark) if benchmark else [None] * len(CLOSING)
                item["offers"].append(dict(minutes=minutes, **quote, **dict(zip(CLOSING, values))))
    return dict(day=day.isoformat(), as_of=stamp(as_of), games=games)


def closing_value(rows, path=DB_PATH):
    """Evaluation only. Grade exact observed pairs against a later three-book consensus.

    Use the fixed tip minus two minutes snapshot as a closing proxy. Returns are
    ratios (0.01 = 1%) at the recorded decision price, not actual fills or P&L.
    """
    cache = {}

    def view(con, day, cutoff):
        for game in replay(con, day, cutoff):
            if not any(_money(game)):
                continue
            tip = game["scheduled_tip_utc"]
            close = utc(tip) - timedelta(minutes=WINDOWS[-1])
            if close <= utc(cutoff):
                continue
            if (day, tip) not in cache:
                cache[day, tip] = {g["game_id"]: g for g in replay(con, day, close)}
            benchmark = _benchmark(game, cache[day, tip], cutoff)
            if benchmark:
                yield dict(game, benchmark=benchmark)

    result = pd.DataFrame(float("nan"), index=rows.index, columns=CLOSING)
    for i, row, game in _as_of(rows, path, view):
        book = getattr(row, "Sportsbook", getattr(row, "book", None))
        if pd.isna(row.ML_Home) or pd.isna(row.ML_Away):
            continue
        for quote in _money(game):
            if not pd.isna(book) and quote["book"] != str(book).strip().lower():
                continue
            if (row.ML_Home, row.ML_Away) == (quote["home_odds"], quote["away_odds"]):
                result.iloc[i] = _prices(quote, game["benchmark"])
                break
    return result
