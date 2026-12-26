"""Run both team-model tasks on the same named rows, preserving home/away identity."""
import numpy as np
import pandas as pd
from colorama import Fore, Style, just_fix_windows_console

from src.Utils import Expected_Value, Kelly_Criterion
from src.Utils.legacy_models import matrix


def predict_batch(frame, totals, family, predict):
    def checked(rows, is_total):
        values = matrix(rows, family, is_total)
        scores = np.asarray(predict(values, is_total), dtype=float)
        if (scores.shape != (len(rows), 3 if is_total else 2)
                or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
                or not np.allclose(scores.sum(axis=1), 1)):
            raise ValueError("Invalid model probabilities")
        return scores

    lines = pd.to_numeric(pd.Series(totals), errors="coerce").to_numpy(dtype=float)
    if len(lines) != len(frame):
        raise ValueError("Expected one total per matchup")
    valid = np.isfinite(lines) & (lines > 0)
    moneyline = checked(frame, False)
    ou = np.full((len(lines), 3), np.nan)
    if valid.any():
        ou[valid] = checked(frame.loc[valid].assign(OU=lines[valid]), True)
    return moneyline, ou


def print_predictions(predictions, totals, games, home_prices, away_prices, kelly):
    just_fix_windows_console()
    ml, ou = predictions
    for (home, away), probs, outcomes, line in zip(games, ml, ou, totals, strict=True):
        winner, loser = (home, away) if probs[1] > probs[0] else (away, home)
        result = "Total unavailable"
        if np.isfinite(outcomes).all():
            index = int(outcomes.argmax())
            label = ("UNDER", "OVER", "PUSH")[index]
            result = f"{Fore.CYAN}{label} {line} ({outcomes[index]:.1%}){Style.RESET_ALL}"
        print(f"{Fore.GREEN}{winner} ({max(probs):.1%}){Style.RESET_ALL} vs "
              f"{Fore.RED}{loser}{Style.RESET_ALL}: {result}")

    print("Experimental team models. EV and full Kelly are diagnostics only.")
    for (home, away), (p_away, p_home), hp, ap in zip(games, ml, home_prices, away_prices, strict=True):
        for team, price, probability in ((home, hp, p_home), (away, ap, p_away)):
            try:
                ev = Expected_Value.expected_value(probability, price)
                size = Kelly_Criterion.calculate_kelly_criterion(price, probability) if kelly else None
            except (TypeError, ValueError):
                print(f"{team} EV: unavailable")
                continue
            color = Fore.GREEN if ev > 0 else Fore.RED
            suffix = f" Fraction of Bankroll: {size:.2f}%" if kelly else ""
            print(f"{team} EV: {color}{ev:.2f}{Style.RESET_ALL}{suffix}")
