"""Full Kelly percentage for the optional legacy diagnostic."""
from src.Utils.Expected_Value import edge, net_odds


def american_to_decimal(american_odds):
    return 1 + net_odds(american_odds)


def calculate_kelly_criterion(american_odds, model_prob):
    return round(max(0, 100 * edge(model_prob, american_odds) / net_odds(american_odds)), 2)
