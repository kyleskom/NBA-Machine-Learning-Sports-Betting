"""American odds, net payouts, and two-sided market probabilities."""
from math import isfinite


def net_odds(odds):
    odds = float(odds)
    if not isfinite(odds) or abs(odds) < 100:
        raise ValueError("Invalid American odds")
    return odds / 100 if odds > 0 else -100 / odds


def no_vig(home, away):
    left, right = (1 / (1 + net_odds(price)) for price in (home, away))
    if not 0.99 <= left + right <= 1.20:
        raise ValueError("Inconsistent two-sided market")
    return left / (left + right)


def edge(probability, odds):
    if not 0 <= probability <= 1:
        raise ValueError("Probability outside [0, 1]")
    return probability * (net_odds(odds) + 1) - 1


def payout(odds):
    return 100 * net_odds(odds)


def expected_value(Pwin, odds):
    return round(100 * edge(Pwin, odds), 2)
