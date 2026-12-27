"""Stage untimed SBR opening and last-seen moneylines, outside live replay."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import pandas as pd
from sbrscrape import headers, sport_dict

from src.forecast import EASTERN, ROOT
from src.Players.http import get_bytes
from src.Players.identity import team_id
from src.Players.store import DB_PATH
from src.Utils.Expected_Value import no_vig
from .normalize import event_status, stamp, utc

STAGING = ROOT / "Data/Backtests/price-archive"
SOURCE = f"https://www.sportsbookreview.com/betting-odds/{sport_dict['NBA']}/money-line/full-game/"


def fetch(day):
    # Same full-game endpoint and embedded Next.js payload as sbrscrape.
    # Its scoreboard flattens opening and latest to just one of the two.
    raw, _ = get_bytes(SOURCE, params={"date": day.isoformat()}, headers=headers)
    receipt = stamp(datetime.now(timezone.utc))
    match = re.search(rb'__NEXT_DATA__" type="application/json">(.*?)</script>', raw, re.S)
    if not match:
        raise ValueError("No SBR data payload")
    tables = json.loads(match[1])["props"]["pageProps"]["oddsTables"]
    rows = [row for table in tables for row in table["oddsTableModel"]["gameRows"]]
    return dict(day=day.isoformat(), received_at=receipt, sha256=hashlib.sha256(raw).hexdigest(), rows=rows)


def snapshots(start, through, directory, online):
    directory.mkdir(parents=True, exist_ok=True)
    day = start
    while day <= through:
        path = directory / f"{day}.json"
        if online:
            board = fetch(day)
            # SBR ages dates out of its public feed. Do not replace a complete
            # board with a later partial or empty response.
            previous = json.loads(path.read_text()) if path.exists() else None
            if previous and len(previous["rows"]) > len(board["rows"]):
                board = previous
            else:
                path.write_text(json.dumps(board))
            time.sleep(1)
        else:
            board = json.loads(path.read_text())
        if board["day"] != day.isoformat():
            raise ValueError(f"Wrong snapshot for {day}")
        yield board
        day += timedelta(days=1)


def nba_finals(players, start, through):
    """Require matching home, away, date and final scores in the NBA archive."""
    with closing(sqlite3.connect(players.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        rows = con.execute("""
            SELECT GAME_DATE, MAX(CASE WHEN HOME_AWAY='HOME' THEN TEAM_ID END),
                   MAX(CASE WHEN HOME_AWAY='AWAY' THEN TEAM_ID END),
                   SUM(CASE WHEN HOME_AWAY='HOME' THEN PTS END),
                   SUM(CASE WHEN HOME_AWAY='AWAY' THEN PTS END), GAME_ID
            FROM player_game_logs JOIN player_game_finals USING (game_id)
            WHERE SOURCE='nba' AND GAME_DATE BETWEEN ? AND ?
            GROUP BY GAME_DATE, GAME_ID
            """, (start.isoformat(), through.isoformat()))
        return {tuple(row[:5]): row[5] for row in rows}


def verified(board, finals):
    """Unverified games and ambiguous or inconsistent sportsbook pairs are excluded."""
    for game in board["rows"]:
        view = game["gameView"]
        status, home_score, away_score = event_status(dict(
            status=view["gameStatusText"], home_score=view["homeTeamScore"], away_score=view["awayTeamScore"]))
        if (status != "final"
                or utc(view["startDate"]).astimezone(EASTERN).date().isoformat() != board["day"]
                or utc(view["startDate"]) >= utc(board["received_at"])):
            continue
        home, away = (team_id(view[s + "Team"]["fullName"]) for s in ("home", "away"))
        gid = finals.get((board["day"], home, away, home_score, away_score))
        if not gid:
            continue
        books = [(q["sportsbook"].strip().lower(), q) for q in game["oddsViews"] if q]
        counts = Counter(book for book, _ in books)
        for book, q in books:
            if (not book or book == "consensus" or book.startswith("unknown")
                    or counts[book] != 1 or q["gameId"] != view["gameId"]):
                continue
            row = dict(day=board["day"], nba_game_id=gid, home_id=home, away_id=away,
                       book=book, evidence="untimed_postgame")
            for label, field in (("open", "openingLine"), ("latest", "currentLine")):
                pair = q.get(field) or {}
                try:
                    no_vig(pair.get("homeOdds"), pair.get("awayOdds"))
                except (TypeError, ValueError):
                    continue
                row[label + "_home"] = pair["homeOdds"]
                row[label + "_away"] = pair["awayOdds"]
            if "open_home" in row or "latest_home" in row:
                yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-day", required=True, type=date.fromisoformat)
    parser.add_argument("--through", required=True, type=date.fromisoformat)
    parser.add_argument("--players-db", type=Path, default=DB_PATH)
    parser.add_argument("--cache", type=Path, default=STAGING)
    parser.add_argument("--output", type=Path, default=STAGING)
    parser.add_argument("--fetch", action="store_true", help="Query SBR instead of using local snapshots")
    args = parser.parse_args(argv)
    if args.from_day > args.through:
        parser.error("--from-day must be no later than --through")
    finals = nba_finals(args.players_db, args.from_day, args.through)
    records, sources = [], []
    for board in snapshots(args.from_day, args.through, args.cache, args.fetch):
        sources.append(dict(day=board["day"], received_at=board["received_at"],
                            sha256=board["sha256"], games=len(board["rows"])))
        records.extend(verified(board, finals))
    prices = pd.DataFrame(records)
    if prices.empty or prices.duplicated(["nba_game_id", "book"]).any():
        parser.error("No verified odds or duplicate game/book pairs. Previous export retained.")
    summary = dict(source=SOURCE + "?date=YYYY-MM-DD", official_finals=len(finals),
                   matched_games=prices.nba_game_id.nunique(), book_games=len(prices),
                   books=sorted(prices.book.unique()),
                   usage="Untimed postgame snapshots. Never use as pregame data, fills or closing lines.")
    args.output.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.output / "prices-untimed.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})
    (args.output / "prices-untimed.source.json").write_text(json.dumps(
        dict(summary, snapshots=sources), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
