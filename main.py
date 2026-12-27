"""Pregame NBA probability estimates. No order execution."""
import argparse
from datetime import datetime
import json
import sqlite3
import sys

from colorama import Fore, Style, just_fix_windows_console

from src.forecast import BOOKS, EASTERN, SOURCES, live, paper
from src.Utils.Expected_Value import expected_value


def matchup(row):
    return datetime.fromisoformat(row["tip"]), row["away"], row["home"]


def compare_books(*, injuries, families):
    forecasts = live.predict_all(list(BOOKS), injuries=injuries, families=families)
    rows = [row for book in BOOKS for row in forecasts.get(book, [])]
    coverage = {book: {matchup(row) for row in forecasts.get(book, [])} for book in BOOKS}
    games = set().union(*coverage.values())
    missing = [name for book, name in BOOKS.items() if book not in forecasts or (games and not coverage[book])]
    if missing:
        print("No usable prices from " + ", ".join(missing) + ".", file=sys.stderr)
    for game in sorted(games):
        absent = [BOOKS[book] for book, available in coverage.items() if available and game not in available]
        if absent:
            _, away, home = game
            print(f"{away} @ {home} has no usable prices from {', '.join(absent)}.", file=sys.stderr)
    # Stable sorting keeps the requested book and model order within each game.
    return sorted(rows, key=matchup)


def legacy(args):
    now = datetime.now(EASTERN)
    rows = live.board([args.odds], now)[args.odds]
    if not rows:
        print("No upcoming games.")
        return
    frame = live.match_frame(rows, now.date())
    lines = [r["total"] for r in rows]
    games = [(r["home"], r["away"]) for r in rows]
    inputs = (lines, frame, games, [r["home_odds"] for r in rows], [r["away_odds"] for r in rows], args.kc)
    if args.xgb or args.A:
        from src.Predict.XGBoost_Runner import xgb_runner
        print("Legacy XGBoost")
        xgb_runner(None, *inputs)
    if args.nn or args.A:
        from src.Predict.NN_Runner import nn_runner
        print("Legacy neural network")
        nn_runner(None, *inputs)


def main(args):
    if args.settle:
        count, units = paper.settle()
        print(f"Settled paper bets across recorded books and versions: {count}, {units:+.2f} units")
        return
    if not args.injuries and (args.xgb or args.nn or args.A):
        legacy(args)
        return
    families = [name for name, enabled in (("xgb", args.xgb), ("neural", args.nn)) if enabled or args.A]
    if args.odds == "all":
        rows = compare_books(injuries=args.injuries, families=families)
    else:
        rows = live.predict_today(args.odds, injuries=args.injuries, families=families, recording=args.record)
    if args.record:
        print(f"New paper observations: {paper.record(rows)}")
    if args.json:
        print(json.dumps(rows, allow_nan=False))
        return
    just_fix_windows_console()
    if not rows:
        print("No upcoming games.")
    previous = None
    for row in rows:
        p = row["home_probability"]
        source = row["source"]
        if args.odds == "all":
            game = matchup(row)
            if game != previous:
                if previous is not None:
                    print()
                tip, away, home = game
                print(f"{away} @ {home}  |  {tip.astimezone(EASTERN):%I:%M %p %Z}")
                previous = game
            print(f"{BOOKS[row['book']]} via {SOURCES.get(source, source)}  |  {row['model']}")
        else:
            label = args.odds
            if source in SOURCES:
                label = f"{BOOKS.get(args.odds, args.odds)} via {SOURCES[source]}"
            print(f"{row['away']} @ {row['home']}  |  {label}  |  {row['model']}")
        if args.injuries:
            if row["injury_status"] == "applied":
                print(f"  NBA report {row['injury_published']} · {row['injury_players_matched']} rotation players matched")
            else:
                print(f"  Standard model · {row['injury_status']}")
        for side, prob in (("away", 1 - p), ("home", p)):
            odds = row[side + "_odds"]
            color = Fore.GREEN if prob >= .5 else Fore.CYAN
            print(f"  {color}{row[side]} {prob:.1%}{Style.RESET_ALL}  {odds:+g}  "
                  f"Estimated EV per $100 {expected_value(prob, odds):+.2f}")
        if "home_margin" in row:
            print(f"  {row['ensemble_size']} models · calibrated through {row['calibrated_through']}"
                  f" · projected home margin {row['home_margin']:+.2f} points")
            if "home_cover" in row:
                print(f"  Home {row['home_handicap']:+g} cover {row['home_cover']:.1%}"
                      f" · away cover {row['away_cover']:.1%} · push {row['push']:.1%}")
        if row["total"] is not None:
            print(f"  Over {row['total']:g} excluding pushes: {row['over_probability']:.1%}")
        print(f"  Real money: PASS  |  Paper simulation: {row['paper_side']}")


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-odds", "--odds", default="manual", type=str.lower,
                        help="Sportsbook key, manual, or all to compare DraftKings, FanDuel and BetMGM")
    parser.add_argument("--injuries", action="store_true", help="Use the experimental NBA report model when covered")
    parser.add_argument("-xgb", action="store_true", help="XGBoost, optionally with --injuries")
    parser.add_argument("-nn", action="store_true", help="Neural network, optionally with --injuries")
    parser.add_argument("-A", action="store_true", help="Both XGBoost and neural forecasts")
    parser.add_argument("-kc", action="store_true", help="Legacy full Kelly diagnostic")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true", help="Record prospective paper forecasts")
    mode.add_argument("--settle", action="store_true", help="Reconcile paper ledger with local finals")
    mode.add_argument("--json", action="store_true", help="Print structured forecasts")
    args = parser.parse_args(argv)
    if args.odds == "all" and (args.record or args.settle or
                               (not args.injuries and (args.xgb or args.nn or args.A))):
        parser.error("--odds all supports on-demand forecasts only. Omit ledger and legacy options.")
    if args.injuries and args.settle:
        parser.error("--injuries applies to pregame forecasts only")
    if not args.injuries and (args.xgb or args.nn or args.A):
        if args.record or args.settle or args.json:
            parser.error("Paper ledger and JSON require the default forecast model")
    elif args.kc:
        parser.error("Kelly sizing is disabled for paper forecasts")
    try:
        main(args)
    except (ValueError, RuntimeError, OSError, sqlite3.Error, EOFError) as exc:
        parser.exit(1, f"Forecast unavailable: {exc}\n")


if __name__ == "__main__":
    cli()
