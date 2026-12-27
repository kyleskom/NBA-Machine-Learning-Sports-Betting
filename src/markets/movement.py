"""Changes between observed pregame quotes. No closing lines or inferred timestamps."""
from collections import defaultdict
from contextlib import closing
from datetime import date
from pathlib import Path
import sqlite3
from statistics import median

import pandas as pd

from src.Players.identity import team_id
from src.Utils.Expected_Value import no_vig
from .normalize import MARKETS, stamp
from .replay import replay
from .store import DB_PATH

MOVEMENT = ["move_" + market for market in MARKETS]
COLUMNS = MOVEMENT + [name + "_books" for name in MOVEMENT]
SPREAD = ["SpreadHome", "SpreadHomeOdds", "SpreadAwayOdds", "SpreadBook", "SpreadReceived", "SpreadFair"]


def _value(quote):
    if quote["market"] == "moneyline":
        return no_vig(quote["home_odds"], quote["away_odds"])
    return quote["line"]


def _observations(con, day, as_of, max_age_seconds):
    """Replay each earlier receipt at its own clock and the latest board at the decision."""
    current = replay(con, day, as_of, max_age_seconds)
    receipts = con.execute("""SELECT received_at FROM requests
        WHERE day=? AND received_at<=? ORDER BY received_at""", (day.isoformat(), stamp(as_of))).fetchall()
    history = defaultdict(list)
    if len(receipts) > 1 and any(game["quotes"] for game in current):
        for (when,) in receipts[:-1]:
            for game in replay(con, day, when, max_age_seconds):
                for quote in game["quotes"]:
                    key = game["game_id"], game["scheduled_tip_utc"], quote["market"], quote["book"]
                    history[key].append(quote)
    return current, len(receipts), history


def movement(con, day, as_of, max_age_seconds=300):
    current, requests, history = _observations(con, day, as_of, max_age_seconds)
    covered = dict.fromkeys(MARKETS, 0)
    games = []
    for game in current:
        deltas = {market: [] for market in MARKETS}
        for quote in game["quotes"]:
            market = quote["market"]
            earlier = history.get((game["game_id"], game["scheduled_tip_utc"], market, quote["book"]))
            if not earlier:
                continue
            anchor = earlier[0]
            # A cached or out-of-order provider update isn't a new observation.
            last_update = max(q["provider_time"] or q["received_at"] for q in earlier)
            if (quote["provider_time"] or quote["received_at"]) <= last_update:
                continue
            deltas[market].append(dict(book=quote["book"], first=anchor["received_at"],
                                       last=quote["received_at"], change=_value(quote) - _value(anchor)))
        features = {}
        for market, pairs in deltas.items():
            covered[market] += bool(pairs)
            features["move_" + market] = median(p["change"] for p in pairs) if pairs else 0.
            features["move_" + market + "_books"] = len(pairs)
        games.append(dict(game, features=features, movement=deltas))
    return dict(day=day.isoformat(), as_of=stamp(as_of), requests=requests,
                games_with_movement=covered, games=games)


def _as_of(rows, path, view):
    """Yield matching games in original positional order, sharing replay per slate cutoff."""
    if rows.empty or path is None or not Path(path).is_file():
        return
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        days = {day for day, in con.execute("SELECT DISTINCT day FROM requests")}
        cache = {}
        for i, row in enumerate(rows.itertuples()):
            day = str(row.Date)[:10]
            cutoff = getattr(row, "cutoff", getattr(row, "observed", None))
            if day not in days or pd.isna(cutoff):
                continue
            key = day, stamp(cutoff)
            if key not in cache:
                games = view(con, date.fromisoformat(day), cutoff)
                cache[key] = {(g["home_id"], g["away_id"]): g for g in games}
            game = cache[key].get((team_id(row.Home), team_id(row.Away)))
            tip = getattr(row, "tip", None)
            if game and (pd.isna(tip) or game["scheduled_tip_utc"] == stamp(tip)):
                yield i, row, game


def build_movement(rows, path=DB_PATH):
    """Median within-book changes in home win probability, signed home spread and total.

    Requires Date, Home, Away and a timezone-aware cutoff or observed timestamp.
    Each market's book count distinguishes missing evidence from unchanged lines.
    """
    def view(con, day, cutoff):
        return movement(con, day, cutoff)["games"]

    result = pd.DataFrame(0., index=rows.index, columns=COLUMNS)
    for i, _, game in _as_of(rows, path, view):
        result.iloc[i] = [game["features"][col] for col in COLUMNS]
    return result


def spread_prices(rows, path=DB_PATH):
    """Pair signed home handicap and both prices. Honor named books, otherwise use the first by name."""
    values = [[None] * len(SPREAD) for _ in range(len(rows))]
    for i, row, game in _as_of(rows, path, replay):
        book = getattr(row, "Sportsbook", getattr(row, "book", None))
        fair = {}
        for q in game["quotes"]:  # replay orders by book, then market
            if not pd.isna(book) and q["book"] != str(book).strip().lower():
                continue
            if q["market"] == "moneyline":
                fair[q["book"]] = _value(q)
            elif q["market"] == "spread":
                values[i] = [q["line"], q["home_odds"], q["away_odds"], q["book"], q["received_at"],
                             fair.get(q["book"])]
                break
    result = pd.DataFrame(values, index=rows.index, columns=SPREAD)
    return result.astype(dict.fromkeys(SPREAD[:3] + ["SpreadFair"], float))
