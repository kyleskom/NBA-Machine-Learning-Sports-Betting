"""Measure cross-book price differences in archived finals. Never issue picks."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.forecast.features import market_probability
from src.Utils.Expected_Value import net_odds


def compare(quotes):
    """Use one response per game, requiring a two-sided price at each book."""
    paired = quotes.pivot(index=["game_id", "request_id", "book"], columns="side",
                          values="american_price").reindex(columns=["home", "away"]).dropna().reset_index()
    paired["fair"] = [market_probability(h, a) for h, a in zip(paired.home, paired.away)]
    paired = paired.dropna(subset=["fair"])
    paired = paired[paired.groupby(["game_id", "request_id"]).book.transform("size") >= 4]
    latest = paired[paired.request_id == paired.groupby("game_id").request_id.transform("max")]
    result = []
    for game, books in latest.groupby("game_id"):
        for side in ("home", "away"):
            net = books[side].map(net_odds)
            peers = np.array([books.fair.drop(i).median() for i in books.index])
            probability = peers if side == "home" else 1 - peers
            result.append(dict(game=game, side=side, books=len(books), best=net.max(),
                               median=net.median(), gain=net.max() - net.median(),
                               max_peer_ev=((net + 1) * probability - 1).max()))
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        quotes = pd.read_sql_query("""
            SELECT game_id, request_id, book, side, american_price
            FROM quotes q JOIN events e USING (game_id, request_id)
            WHERE market='moneyline' AND period='full_game' AND e.status='final'
        """, con)
    results = compare(quotes)
    if results.empty:
        parser.error("No finals with four paired books")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    results.to_csv(args.out, index=False)
    print("Postgame archive only. No execution or profit inference.")
    print(results.describe().round(4))
    print("Better payout than median", (results.gain > 0).sum(), "of", len(results))
    print("Sides with at least 2% implied return vs other books", (results.max_peer_ev >= .02).sum())


if __name__ == "__main__":
    main()
