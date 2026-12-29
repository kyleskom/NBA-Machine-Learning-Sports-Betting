"""Ordered numeric inputs. Team order and line placement are part of each model."""
STATS = (
    "GP W L W_PCT MIN FGM FGA FG_PCT FG3M FG3A FG3_PCT FTM FTA FT_PCT "
    "OREB DREB REB AST TOV STL BLK BLKA PF PFD PTS PLUS_MINUS"
).split()
TEAM = STATS + [f"{stat}_RANK" for stat in STATS]
REST = ["Days-Rest-Home", "Days-Rest-Away"]
MATCHUP = TEAM + [f"{stat}.1" for stat in TEAM]


def feature_names(family, totals):
    if family not in {"nn", "xgb", "logistic"}:
        raise ValueError(f"Unknown model family {family}")
    line = ["OU"] if totals else []
    return MATCHUP + (REST + line if family == "nn" else line + REST)
