"""Same-width alternatives to adding six raw injury revisions to XGBoost."""
import numpy as np
import pandas as pd
from scipy.special import expit

from . import closing_study, ensemble, late_lineups, lineup_study

CONFIGS = lineup_study.CONFIGS["xgb"]
CONTROLS = {"refresh": "early", "changes": "zeros", "blend": "early",
            "pressure": "zeros", "roles": "early"}
GROUPS = list(CONTROLS)


def designs(base, changes):
    """Transform one game at a time, never using labels or a future distribution."""
    frames = closing_study.updates(base, changes, late_lineups.COLUMNS)
    early, refreshed = frames["early"], frames["refresh"]
    delta = changes.loc[early.index]
    # Shrink the report change to reduce the effect of uncertain late statuses.
    frames["blend"] = (early + refreshed) / 2

    # Keep the residual between the minutes model and the simple injury
    # projection fixed, moving only the three directly comparable role inputs.
    roles = refreshed.copy()
    for name in ("creation", "perimeter", "depth"):
        roles["dynamic_" + name] += delta["late_" + name]
    frames["roles"] = roles

    # A move from questionable to out changes two report counts in opposite
    # directions. Combine their minute effects before estimating net pressure.
    lost = delta.late_out + delta.late_uncertain
    # Recover home and away changes from their sum and difference. Gross
    # turnover can be high even if the two sides offset one another.
    total = delta.late_out_sum + delta.late_uncertain_sum
    turnover = ((total + lost).abs() + (total - lost).abs()) / 2
    fair = expit(early.market)
    sensitivity = 4 * fair * (1 - fair)
    pressure = pd.DataFrame(dict(
        late_lost=lost, late_largest=delta.late_largest, late_creation=delta.late_creation,
        late_lost_weighted=lost * sensitivity, late_creation_weighted=delta.late_creation * sensitivity,
        late_disagreement=turnover * (early.sim_home - fair)))
    if not np.isfinite(pressure.to_numpy()).all():
        raise ValueError("Incomplete late injury interactions")
    frames["pressure"] = early.join(pressure)
    return frames


def fit_members(rows, frames, key, group, folds, *, count=ensemble.MEMBERS):
    return lineup_study.fit_members(rows, frames[group].loc[rows.index], "xgb", key, group, folds, count=count)
