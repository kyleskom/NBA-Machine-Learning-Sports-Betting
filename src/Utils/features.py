"""Ordered numeric inputs. Team order and line placement are part of each model."""

from itertools import zip_longest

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


def canonical_columns(columns):
    """Older live frames used repeated labels for the two 52-column team blocks."""
    columns = list(columns)
    n = len(TEAM)
    if columns[:2 * n] == TEAM + TEAM:
        columns[:2 * n] = MATCHUP
    return columns


def check_order(actual, expected):
    """Check position and multiplicity, including equal-width permutations."""
    for index, (got, want) in enumerate(zip_longest(actual, expected, fillvalue="<end>")):
        if got != want:
            raise ValueError(f"Feature {index}: expected {want}, got {got}")


def ordered_inputs(frame, family, totals):
    """Runner inputs are named matchup columns plus an optional appended line."""
    frame = frame.set_axis(canonical_columns(frame.columns), axis=1)
    check_order(frame.columns, MATCHUP + REST + (["OU"] if totals else []))
    return frame[feature_names(family, totals)].to_numpy(dtype=float)
