"""Exploratory groups for the rolling feature study. Never used in live inference."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

GROUPS = {
    "moneyline": {
        "Rebounding": ["orb", "drb"],
        "Ball movement & defense": ["ast", "steal", "block"],
        "Shot profile": ["twop", "triple", "ft"],
        "Recent form": ["last_net", "surprise"],
        "Elo": ["elo"],
        "Early season": ["early", "early_net", "early_rating"],
        "Price margin": ["vig", "price_slope", "home_dog"],
        "Game total": ["matchup", "market_total"],
        "May/June": ["late", "late_strength"],
    },
    "total": {
        "Rebounding": ["orb_sum", "drb_sum"],
        "Ball movement & defense": ["ast_sum", "steal_sum", "block_sum"],
        "Shot profile": ["twop_sum", "ft_sum", "noise"],
        "Recent scoring": ["ou_surprise", "recent_total"],
        "Efficiency": ["ortg_sum", "drtg_sum"],
        "Early season": ["early"],
        "Price margin": ["vig"],
        "May/June": ["late"],
    },
}


def history_features(rows):
    """Only archived, eligible results. Update ratings after scoring the whole date."""
    history = defaultdict(lambda: deque(maxlen=10))
    elo = defaultdict(float)
    values = {}
    last = None

    def average(team):
        # Five neutral games to shrink small samples.
        return sum(history[team], np.zeros(4)) / (5 + len(history[team]))

    for day, slate in rows.groupby("Date", sort=True):
        if last is not None and (pd.Timestamp(day) - pd.Timestamp(last)).days > 50:
            history.clear()
            for team in elo:
                elo[team] *= .6
        last = day
        for r in slate.itertuples():
            home, away = average(r.Home), average(r.Away)
            values[r.Index] = [home[0] - away[0], home[1] - away[1], home[2] + away[2],
                               home[3] + away[3], elo[r.Home] - elo[r.Away]]
        for r in slate.itertuples():
            win = int(r.Win_Margin > 0)
            expected = 1 / (1 + 10 ** ((elo[r.Away] - elo[r.Home] - 60) / 400))
            for team, sign in [(r.Home, 1), (r.Away, -1)]:
                elo[team] += sign * 20 * (win - expected)
                history[team].append([sign * r.Win_Margin, sign * (win - r.fair),
                                      r.Score - r.OU, r.Score])
    names = ["last_net", "surprise", "ou_surprise", "recent_total", "elo"]
    return pd.DataFrame.from_dict(values, orient="index", columns=names).reindex(rows.index)


def rates(rows, suffix):
    def stat(key):
        return rows[key + suffix].astype(float)

    poss = stat("FGA") + .44 * stat("FTA") - stat("OREB") + stat("TOV")
    return pd.DataFrame({
        "orb": stat("OREB") / (stat("FGA") - stat("FGM")),
        "drb": stat("DREB") / poss, "ast": stat("AST") / stat("FGM"),
        "steal": stat("STL") / poss, "block": stat("BLK") / poss,
        "twop": (stat("FGM") - stat("FG3M")) / (stat("FGA") - stat("FG3A")),
        "triple": stat("FG3A") / stat("FGA"), "ft": stat("FT_PCT"),
        "ortg": 100 * stat("PTS") / poss, "drtg": 100 * (stat("PTS") - stat("PLUS_MINUS")) / poss,
    })


def extend(rows, base):
    home, away = rates(rows, ""), rates(rows, ".1")
    x = pd.concat([base, home - away, (home + away).add_suffix("_sum"), history_features(rows)], axis=1)
    x["noise"] = x.market.abs() * (x.shot_mix - .75)
    odds = rows[["ML_Home", "ML_Away"]].astype(float)
    x["vig"] = (odds.abs().where(odds < 0, 100) / (100 + odds.abs())).sum(axis=1) - 1
    x["price_slope"] = x.market * (x.vig - .04)
    x["early"] = 1 / (10 + rows.GP) + 1 / (10 + rows["GP.1"])
    x["early_net"] = x.net * x.early
    x["early_rating"] = x.market * x.early
    x["market_total"] = x.market * (x.line - 220)
    x["matchup"] = x.line - 220
    x["home_dog"] = (x.market < 0).astype(int)
    x["late"] = pd.to_datetime(rows.Date).dt.month.isin([5, 6]).astype(int)
    x["late_strength"] = x.late * x.market
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Undefined candidate feature")
    return x
