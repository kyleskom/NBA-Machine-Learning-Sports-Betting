"""Retrospective pregame totals inputs. Live use would also require receipt-time checks.

Team and market columns come from study.data. Verified NBA logs supply
opponent opportunities and projected player mixes from strictly earlier
Eastern dates. A change in observed minutes is not an injury designation.
"""
from collections import defaultdict
from contextlib import closing
from datetime import date
from itertools import groupby
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.Players.store import DB_PATH
from . import rotation, situations
from .features import TOTAL

GROUPS = {
    "Base": TOTAL,
    "Team efficiency": ["ortg_sum", "drtg_sum", "ast_sum", "tempo_gap", "expected_points_gap"],
    "Shot profile": ["twop_sum", "three_pct_sum", "ft_sum", "shot_variance"],
    "Rest": ["rest_sum", "rest_gap", "both_b2b", "long_break"],
    "Recent scoring": ["ou_surprise", "recent_total"],
    "Market context": ["early", "late", "vig", "spread_disagreement", "integer_line"],
    "Matchup": ["match_efg_sum", "match_tov_sum", "match_orb_sum", "match_fta_sum"],
    "Player workload": ["rot_minutes_yesterday_sum", "rot_minutes_4d_sum"],
    "Player production": ["rot_creation_sum", "rot_true_shooting_sum", "rot_turnovers_sum",
                          "rot_creation_shift_sum"],
    "Rotation continuity": ["rot_covered", "rot_overlap_sum", "rot_top5_share_sum"],
}


def _prior_logs(rows, path):
    """Sum the same player projections and matchup rates used by the side model."""
    names = GROUPS["Matchup"] + ["rot_covered"] + [col + "_sum" for col in rotation.COLUMNS[2:]]
    values = np.zeros((len(rows), len(names)))
    if rows.empty or path is None or not Path(path).is_file():
        return pd.DataFrame(values, columns=names, index=rows.index)

    slates = defaultdict(list)
    for i, (day, home, away) in enumerate(zip(rows.Date, rows.Home, rows.Away, strict=True)):
        slates[date.fromisoformat(day)].append((i, team_id(home), team_id(away)))
    last = max(slates)
    boxes = situations._boxes(path, last)
    history = rotation._History()
    neutral = np.array([.53, .13, .24, .25])
    attack = defaultdict(lambda: neutral.copy())
    allowed = defaultdict(lambda: neutral.copy())
    previous = None
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        cursor = con.execute(rotation.LOGS, (last.isoformat(),))
        logs = groupby(cursor, key=lambda r: r[:4])
        upcoming = next(logs, None)
        for day in sorted(boxes.keys() | slates.keys()):
            if previous and (day - previous).days > 50:
                attack.clear()
                allowed.clear()
            previous = day
            while upcoming and date.fromisoformat(upcoming[0][0]) < day:
                history.add(*upcoming)
                upcoming = next(logs, None)
            for i, h, a in slates.get(day, []):
                # Center around a neutral matchup, including when both sides
                # have no prior boxes. Opposing defensive rebounds supply
                # the denominator for attacking rebound opportunities.
                values[i, :4] = (attack[h] * allowed[a] + attack[a] * allowed[h]) / neutral - 2 * neutral
                home = history.project(h, day.toordinal())
                away = history.project(a, day.toordinal())
                if home is not None and away is not None:
                    values[i, 4] = 1.
                    values[i, 5:] = home + away
            for (h, a), (_, _, host, visitor) in boxes.get(day, {}).items():
                for team, opponent, rates in ((h, a, host), (a, h, visitor)):
                    attack[team] += .08 * (rates - attack[team])
                    allowed[opponent] += .08 * (rates - allowed[opponent])
    return pd.DataFrame(values, columns=names, index=rows.index)


def build_totals(rows, x, path=DB_PATH):
    """Return ordered, grouped numeric inputs for totals models only."""
    if not rows.index.equals(x.index):
        raise ValueError("Misaligned game and feature rows")
    frame = x.copy()
    home = rows["Days-Rest-Home"].astype(float).clip(upper=4)
    away = rows["Days-Rest-Away"].astype(float).clip(upper=4)
    frame["rest_sum"] = home + away
    frame["rest_gap"] = (home - away).abs()
    frame["both_b2b"] = ((home == 1) & (away == 1)).astype(float)
    frame["long_break"] = ((home == 4) | (away == 4)).astype(float)
    frame["three_pct_sum"] = rows.FG3_PCT + rows["FG3_PCT.1"]
    # Independent Bernoulli shot variance proxy from both teams' prior 3PA.
    frame["shot_variance"] = sum(9 * rows["FG3A" + s] * rows["FG3_PCT" + s] *
                                 (1 - rows["FG3_PCT" + s]) for s in ("", ".1"))

    def pace(s):
        attempts = rows["FGA" + s] + .44 * rows["FTA" + s]
        return (attempts - rows["OREB" + s] + rows["TOV" + s]) * 48 / rows["MIN" + s]

    frame["tempo_gap"] = (pace("") - pace(".1")).abs()
    # Mean tempo times combined efficiency. Offense and defense each get
    # half weight, using the same possession approximation as candidates.
    frame["expected_points_gap"] = frame.pace * (frame.ortg_sum + frame.drtg_sum) / 400 - frame.line
    frame["spread_disagreement"] = frame.spread_gap.abs()
    frame["integer_line"] = (frame.line % 1 == 0).astype(float)
    logs = _prior_logs(rows, path)
    frame[logs.columns] = logs
    groups = {key: list(cols) for key, cols in GROUPS.items()}
    result = frame[[col for group in groups.values() for col in group]].astype(float)
    if result.columns.duplicated().any() or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid totals features")
    return result, groups
