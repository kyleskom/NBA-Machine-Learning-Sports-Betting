def american_to_decimal(american_odds):
    """Return net profit per unit, rounded before calculating Kelly."""
    profit = american_odds / 100 if american_odds >= 100 else 100 / abs(american_odds)
    return round(profit, 2)


def calculate_kelly_criterion(american_odds, model_prob):
    """Return the nonnegative percentage of bankroll."""
    profit = american_to_decimal(american_odds)
    if profit == 0:  # An extreme favorite can round down to a zero payout.
        return 0
    percent = round(100 * (profit * model_prob - (1 - model_prob)) / profit, 2)
    return percent if percent > 0 else 0
