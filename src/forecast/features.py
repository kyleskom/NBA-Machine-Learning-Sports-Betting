"""One feature contract for the prior-day team snapshot and two-sided quotes."""
import numpy as np
import pandas as pd

from src.Utils.Expected_Value import no_vig
from .availability import COLUMNS as REPORT

TEAM = ["net", "win", "efg", "turnovers", "free_throws", "boards", "rest", "b2b"]
MONEY = ["market", "market_tail", *TEAM]
TOTAL = ["line", "scoring_gap", "pace", "shot_mix", "fatigue", "imbalance"]
REPORT_TOTAL = [c + "_sum" for c in REPORT]
SCHEMAS = {"injury_moneyline": MONEY + REPORT, "injury_total": TOTAL + REPORT_TOTAL,
           "team": TEAM, "calibration": ["market"], "moneyline": MONEY,
           "total": TOTAL, "intercept": []}


def valid_total(value):
    try:
        value = float(value)
        return 120 <= value <= 350 and (value * 2).is_integer()
    except (TypeError, ValueError):
        return False


def market_probability(home, away):
    try:
        return no_vig(home, away)
    except (TypeError, ValueError):
        return np.nan


def build(frame, totals=True):
    """Build pregame statistics. With totals=None, include only available lines."""
    if totals is None:
        valid = frame.OU.notna()
        if valid.any() and not valid.all():
            return build(frame, False).join(build(frame[valid])[TOTAL])
        totals = valid.all()

    def side(suffix, location):
        def stat(name):
            return frame[name + suffix].astype(float)

        gp = stat("GP")
        fga = stat("FGA")
        possessions = fga + 0.44 * stat("FTA") - stat("OREB") + stat("TOV")
        if (gp < 1).any() or (fga <= 0).any() or (possessions <= 0).any():
            raise ValueError("Invalid team history")
        # Damp volatile early-season records toward a neutral team.
        weight = gp / (gp + 10)
        rest = frame["Days-Rest-" + location].astype(float)
        if (rest < 1).any():
            raise ValueError("Invalid rest interval")
        return pd.DataFrame({
            "net": weight * 100 * stat("PLUS_MINUS") / possessions,
            "win": weight * (stat("W_PCT") - 0.5),
            "efg": (stat("FGM") + 0.5 * stat("FG3M")) / fga,
            "turnovers": stat("TOV") / possessions,
            "free_throws": stat("FTA") / fga,
            "boards": stat("OREB") / possessions,
            "rest": rest.clip(upper=4), "b2b": (rest == 1).astype(float),
            "pace": possessions * 48 / stat("MIN"),
            "shot_mix": stat("FG3A") / fga,
            "scoring": stat("PTS") - stat("PLUS_MINUS") / 2,
        })

    home, away = side("", "Home"), side(".1", "Away")
    values = home[TEAM] - away[TEAM]
    p = frame["fair"].astype(float)
    values["market"] = np.log(p / (1 - p))
    values["market_tail"] = values.market * values.market.abs()
    if totals:
        values["line"] = frame.OU.astype(float)
        values["scoring_gap"] = home.scoring + away.scoring - values.line
        values["pace"] = home.pace + away.pace
        values["shot_mix"] = home.shot_mix + away.shot_mix
        values["fatigue"] = home.b2b + away.b2b
        values["imbalance"] = values.market.abs()
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Non-finite features")
    return values
