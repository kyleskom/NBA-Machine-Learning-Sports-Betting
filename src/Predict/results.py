"""Print the same game and price information for both prediction models."""
import numpy as np
import pandas as pd
from colorama import Fore, Style

from src.Utils import Expected_Value, Kelly_Criterion


def totals_frame(frame, lines):
    """Keep original game positions so missing totals never shift later picks."""
    values = pd.to_numeric(pd.Series(lines), errors="coerce").to_numpy(dtype=float)
    positions = np.flatnonzero(np.isfinite(values) & (values > 0))
    return frame.iloc[positions].assign(OU=values[positions]), positions


def print_results(games, probabilities, totals, lines, home_odds, away_odds, kelly):
    for i, (home, away) in enumerate(games):
        winner = int(np.argmax(probabilities[i]))
        first, second = (home, away) if winner else (away, home)
        color = Fore.GREEN if winner else Fore.RED
        other = Fore.RED if winner else Fore.GREEN
        result = (f"{color}{first}{Style.RESET_ALL} ({probabilities[i][winner]:.1%})"
                  f" vs {other}{second}{Style.RESET_ALL}")
        if i in totals:
            pick = int(np.argmax(totals[i]))
            label = ("UNDER", "OVER", "PUSH")[pick]
            color = Fore.MAGENTA if pick == 0 else Fore.BLUE
            result += f": {color}{label}{Style.RESET_ALL} {lines[i]} ({totals[i][pick]:.1%})"
        print(result)

    print("------------Expected Value & Kelly Criterion-----------" if kelly else
          "---------------------Expected Value--------------------")
    for i, (home, away) in enumerate(games):
        for team, quote, probability in ((home, home_odds[i], probabilities[i][1]),
                                         (away, away_odds[i], probabilities[i][0])):
            if pd.isna(quote) or not str(quote).strip() or float(quote) == 0:
                print(f"{team} EV: unavailable")
                continue
            odds = int(quote)
            ev = Expected_Value.expected_value(float(probability), odds)
            color = Fore.GREEN if ev > 0 else Fore.RED
            result = f"{team} EV: {color}{ev}{Style.RESET_ALL}"
            if kelly:
                fraction = Kelly_Criterion.calculate_kelly_criterion(odds, float(probability))
                result += f" Fraction of Bankroll: {fraction}%"
            print(result)
