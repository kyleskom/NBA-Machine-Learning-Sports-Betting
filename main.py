"""Today's NBA moneyline and totals predictions."""

import argparse
from datetime import datetime
from functools import partial
from zoneinfo import ZoneInfo

import pandas as pd
import toml
from colorama import colorama_text

from src.DataProviders.SbrOddsProvider import SbrOddsProvider
from src.paths import CONFIG_PATH, DATA_DIR
from src.Predict import NN_Runner, XGBoost_Runner
from src.Predict.inputs import get_matchups, prepare_inputs, scheduled_games
from src.Predict.results import predict_games, print_predictions
from src.Utils.tools import (
    create_todays_games,
    create_todays_games_from_odds,
    get_json_data,
    get_todays_games_json,
    to_data_frame,
)

LIVE = toml.load(CONFIG_PATH)["live"]
YEAR = LIVE["season"].split("-")[0]
TODAYS_GAMES_URL = LIVE["games_url"].format(year=YEAR)
DATA_URL = LIVE["stats_url"].format(season=LIVE["season"])
SCHEDULE_PATH = DATA_DIR / LIVE["schedule"].format(year=YEAR)
XGB_HEADER = "---------------XGBoost Model Predictions---------------"
NN_HEADER = "------------Neural Network Model Predictions-----------"
SEPARATOR = "-------------------------------------------------------"


def load_schedule():
    return pd.read_csv(SCHEDULE_PATH, parse_dates=["Date"], date_format="%d/%m/%Y %H:%M")


def resolve_games(odds, sportsbook, *, interactive=True):
    if not odds:
        if not interactive:
            return [], None
        response = get_todays_games_json(TODAYS_GAMES_URL)
        if response is not None:
            return create_todays_games(response), None
        print("Live schedule unavailable. Using the local schedule (US Eastern dates).")
        day = datetime.now(ZoneInfo("America/New_York")).date()
        return scheduled_games(load_schedule(), day), None
    games = create_todays_games_from_odds(odds)
    if interactive and games:
        print(f"------------------{sportsbook} odds data------------------")
        for home, away in games:
            prices = odds[f"{home}:{away}"]
            hp = prices.get(home, {}).get("money_line_odds")
            ap = prices.get(away, {}).get("money_line_odds")
            print(f"{away} ({ap}) @ {home} ({hp})")
    return games, odds


def load_slate(sportsbook, *, interactive=False):
    odds = SbrOddsProvider(sportsbook=sportsbook).get_odds() if sportsbook else None
    pairs, odds = resolve_games(odds, sportsbook, interactive=interactive)
    games = get_matchups(pairs, odds, input)
    if not games:
        return [], pd.DataFrame()
    stats = to_data_frame(get_json_data(DATA_URL))
    return prepare_inputs(games, stats, load_schedule(), datetime.today())


def predict_board(sportsbook):
    """Flask uses structured results and never falls back to console prompts."""
    games, frame = load_slate(sportsbook)
    return predict_games(games, frame, XGBoost_Runner.probabilities)


def create_todays_games_data(games, df, odds, schedule_df, today):
    """Original five-output API for scripts supplying their own team stats."""
    matchups = get_matchups(games, odds or None, input)
    accepted, frame = prepare_inputs(matchups, df, schedule_df, today)
    return (
        frame.to_numpy(dtype=float), [game.total for game in accepted], frame,
        [game.home_odds for game in accepted], [game.away_odds for game in accepted],
    )


@colorama_text()
def run_models(data, normalized_data, todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, args):
    """Compatibility entry point for prebuilt arrays."""
    inputs = todays_games_uo, frame_ml, games, home_team_odds, away_team_odds, args.kc
    if args.xgb:
        print(XGB_HEADER)
        XGBoost_Runner.xgb_runner(data, *inputs)
        print(SEPARATOR)
    if args.nn:
        print(NN_HEADER)
        NN_Runner.nn_runner(normalized_data, *inputs)
        print(SEPARATOR)


def main(args):
    games, frame = load_slate(args.odds, interactive=True)
    if not games:
        print("No games found.")
        return
    with colorama_text():
        if args.xgb or args.A:
            print(XGB_HEADER)
            score = partial(XGBoost_Runner.probabilities, raw=getattr(args, "raw", False))
            print_predictions(predict_games(games, frame, score), args.kc)
            print(SEPARATOR)
        if args.nn or args.A:
            print(NN_HEADER)
            print_predictions(predict_games(games, frame, NN_Runner.probabilities), args.kc, home_first=True)
            print(SEPARATOR)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-xgb", action="store_true", help="Run with XGBoost Model")
    parser.add_argument("-nn", action="store_true", help="Run with Neural Network Model")
    parser.add_argument("-A", action="store_true", help="Run all Models")
    parser.add_argument("-odds", help="Sportsbook (fanduel, draftkings, betmgm, pointsbet, caesars, wynn, bet_rivers_ny)")
    parser.add_argument("-kc", action="store_true", help="Show the Kelly percentage of bankroll")
    parser.add_argument("--raw", action="store_true", help="Use raw XGBoost probabilities without calibration")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
