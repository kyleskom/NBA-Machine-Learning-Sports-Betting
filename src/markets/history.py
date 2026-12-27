"""Export timestamped pregame offers and T−2 closing proxies from local market receipts."""
import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3

from src.forecast import ROOT
from .intelligence import clv
from .normalize import stamp, utc
from .store import DB_PATH


def export(con, start, through, as_of, output, max_age_seconds=300):
    """One JSON line per observed matchup. Never infer quotes from untimed historical rows."""
    days = con.execute("""SELECT DISTINCT day FROM requests WHERE day BETWEEN ? AND ?
                       AND received_at<=? ORDER BY day""",
                       (start.isoformat(), through.isoformat(), stamp(as_of)))
    counts = dict(observed_days=0, games=0, due=0, decision_pairs=0, closing_pairs=0,
                  three_book_closes=0, games_with_clv=0, provider_timed=0, receipt_only=0)
    for (day,) in days:
        counts["observed_days"] += 1
        slate = clv(con, date.fromisoformat(day), as_of, max_age_seconds)
        for game in slate["games"]:
            counts["games"] += 1
            counts["due"] += game["due"]
            counts["decision_pairs"] += len(game["offers"])
            counts["closing_pairs"] += len(game["closing_quotes"])
            counts["three_book_closes"] += len(game["closing_quotes"]) >= 3
            counts["games_with_clv"] += any(q["close_books"] for q in game["offers"])
            for quote in game["offers"] + game["closing_quotes"]:
                quote["clock"] = "provider_timed" if quote["provider_time"] else "receipt_only"
                counts[quote["clock"]] += 1
            print(json.dumps(dict(day=day, as_of=slate["as_of"], max_age_seconds=max_age_seconds,
                                  **game)), file=output)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--from-day", type=date.fromisoformat, default=date.min)
    parser.add_argument("--through", type=date.fromisoformat, default=date.max)
    parser.add_argument("--as-of", type=datetime.fromisoformat, default=datetime.now(timezone.utc))
    parser.add_argument("--max-age-seconds", type=int, default=300)
    parser.add_argument("--output", type=Path, default=ROOT / "Data/Backtests/price-history.jsonl")
    args = parser.parse_args(argv)
    if args.from_day > args.through or args.max_age_seconds < 0 or args.as_of.utcoffset() is None:
        parser.error("Use ordered dates, a nonnegative maximum age and an offset-aware timestamp")
    if args.output.resolve() == args.db.resolve():
        parser.error("Output path must differ from database")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        with args.output.open("w") as output:
            report = export(con, args.from_day, args.through, utc(args.as_of), output, args.max_age_seconds)
    print(json.dumps(dict(report, output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
