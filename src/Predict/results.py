"""Matchups, model outputs and terminal presentation shared by both runners."""

from dataclasses import dataclass

import numpy as np
from colorama import Fore, Style

from src.Utils.Expected_Value import expected_value
from src.Utils.Kelly_Criterion import calculate_kelly_criterion

PICKS = ("UNDER", "OVER", "PUSH")


def number(value):
    """Leave a missing market unavailable while retaining the other markets."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(value) or value == 0:
        return None
    return int(value) if value.is_integer() else value


def price(value):
    value = number(value)
    return value if isinstance(value, int) and abs(value) >= 100 else None


@dataclass(frozen=True)
class Matchup:
    home: str
    away: str
    total: float | None
    home_odds: int | None
    away_odds: int | None

    @classmethod
    def from_prices(cls, home, away, total, home_odds, away_odds):
        line = number(total)
        return cls(home, away, line if line and line > 0 else None,
                   price(home_odds), price(away_odds))


@dataclass(frozen=True)
class Prediction(Matchup):
    # The class order matches the training labels. Retain full precision for EV.
    moneyline: tuple[float, float]  # away, home
    totals: tuple[float, float, float] | None  # under, over, push

    @property
    def winner(self):
        return self.home if self.moneyline[1] > self.moneyline[0] else self.away

    @property
    def confidence(self):
        return max(self.moneyline) * 100

    @property
    def ou_pick(self):
        return PICKS[np.argmax(self.totals)] if self.totals else None

    @property
    def ou_confidence(self):
        return max(self.totals) * 100 if self.totals else None

    @property
    def home_ev(self):
        if self.home_odds is not None:
            return float(expected_value(self.moneyline[1], self.home_odds))

    @property
    def away_ev(self):
        if self.away_odds is not None:
            return float(expected_value(self.moneyline[0], self.away_odds))


def predict_games(games, frame, predict):
    """Score all moneylines and only rows with a total, keeping the original order."""
    if len(games) != len(frame):
        raise ValueError("Expected one feature row per matchup")
    if not games:
        return []

    def probabilities(rows, totals):
        values = np.asarray(predict(rows, totals), dtype=float)
        if (values.shape != (len(rows), 3 if totals else 2)
                or not np.isfinite(values).all() or (values < 0).any()
                or (values > 1).any() or not np.allclose(values.sum(axis=1), 1)):
            raise ValueError("Invalid model probability matrix")
        return values

    moneyline = probabilities(frame, False)
    priced = [i for i, game in enumerate(games) if game.total is not None]
    totals = {}
    if priced:
        rows = frame.iloc[priced].assign(OU=[games[i].total for i in priced])
        totals = dict(zip(priced, map(tuple, probabilities(rows, True)), strict=True))
    return [
        Prediction(**vars(game), moneyline=tuple(moneyline[i]), totals=totals.get(i))
        for i, game in enumerate(games)
    ]


def format_game(game, *, home_first):
    """NN prints home first. XGBoost prints the winner first."""
    home_won = game.winner == game.home
    reset = Style.RESET_ALL
    confidence = f"{Fore.CYAN} ({round(game.confidence, 1)}%){reset}"
    home_green = home_won or not home_first
    home = f"{Fore.GREEN if home_green else Fore.RED}{game.home}{reset}"
    away = f"{Fore.RED if home_green else Fore.GREEN}{game.away}{reset}"
    if home_won:
        home += confidence
    else:
        away += confidence
    teams = (home, away) if home_first or home_won else (away, home)
    pick = game.ou_pick
    if pick is None:
        return f"{teams[0]} vs {teams[1]}: Total unavailable"
    color = {"UNDER": Fore.MAGENTA, "OVER": Fore.BLUE, "PUSH": Fore.YELLOW}[pick]
    return (f"{teams[0]} vs {teams[1]}: {color}{pick} {reset}{game.total}{reset}"
            f"{Fore.CYAN} ({round(game.ou_confidence, 1)}%){reset}")


def print_predictions(results, kelly, *, home_first=False):
    for game in results:
        print(format_game(game, home_first=home_first))
    print("------------Expected Value & Kelly Criterion-----------" if kelly else
          "---------------------Expected Value--------------------")
    for game in results:
        for team, odds, ev, probability in (
            (game.home, game.home_odds, game.home_ev, game.moneyline[1]),
            (game.away, game.away_odds, game.away_ev, game.moneyline[0]),
        ):
            if odds is None:
                print(f"{team} EV: unavailable")
                continue
            color = Fore.GREEN if ev > 0 else Fore.RED
            suffix = ""
            if kelly:
                size = calculate_kelly_criterion(odds, probability)
                suffix = f" Fraction of Bankroll: {size}%"
            print(f"{team} EV: {color}{ev}{Style.RESET_ALL}{suffix}")


def legacy_games(games, totals, home_prices, away_prices):
    return [Matchup.from_prices(home, away, line, hp, ap)
            for (home, away), line, hp, ap in zip(games, totals, home_prices, away_prices, strict=True)]
