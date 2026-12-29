def expected_value(Pwin, odds):
    """Net expected value of a 100-unit stake, preserving the original keyword names."""
    loss = (1 - Pwin) * 100
    return round(Pwin * payout(odds) - loss, 2)


def payout(odds):
    return odds if odds > 0 else (100 / -odds) * 100
