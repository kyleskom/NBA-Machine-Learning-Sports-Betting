"""Capture one Eastern slate or inspect the local evidence without a network call."""
import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json

from . import DB_PATH, collect, connect, coverage, pilot, replay
from .intelligence import PLAYER_PATH, clv, intelligence
from .movement import movement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    views = {"coverage": coverage, "pilot": pilot, "replay": replay, "movement": movement,
             "intelligence": intelligence, "clv": clv}
    parser.add_argument("action", choices=("collect", *views))
    parser.add_argument("--day", type=date.fromisoformat, required=True, help="Eastern date YYYY-MM-DD")
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--players-db", default=PLAYER_PATH, help="Local injury revision archive for intelligence")
    parser.add_argument("--as-of", type=datetime.fromisoformat, help="Offset-aware ISO timestamp")
    parser.add_argument("--max-age-seconds", type=int, default=300)
    args = parser.parse_args()
    if args.action == "collect" and args.as_of is not None:
        parser.error("collect always records the actual receipt time")
    if args.as_of and args.as_of.utcoffset() is None:
        parser.error("--as-of requires a timezone offset")
    if args.max_age_seconds < 0:
        parser.error("--max-age-seconds must be nonnegative")
    with closing(connect(args.db)) as con:
        if args.action == "collect":
            result = collect(con, args.day)
        else:
            view = views[args.action]
            kwargs = {"players_path": args.players_db} if view is intelligence else {}
            result = view(con, args.day, args.as_of or datetime.now(timezone.utc), args.max_age_seconds, **kwargs)
    print(json.dumps(result, indent=2))
    if args.action == "collect" and result["outcome"] not in ("ok", "empty_slate"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
