"""Late injury alternatives for the adjusted neural moneyline model."""
import numpy as np
import pandas as pd

from . import closing_study, ensemble, late_lineups, lineup_study
from .train import split

CONFIGS = lineup_study.CONFIGS["neural"]
CONTROLS = {"refresh": "early", "changes": "zeros", "partial": "early",
            "bounded": "zeros", "gated": "early"}
GROUPS = tuple(CONTROLS)
# Fixed saturation scales, in projected minutes and per-game scoring/shot units.
SCALES = {"late_out": 30., "late_uncertain": 20., "late_largest": 15.,
          "late_creation": 5., "late_depth": 12., "late_perimeter": 1.5}


def designs(base, changes):
    frames = closing_study.updates(base, changes, late_lineups.COLUMNS)
    early = frames["early"]
    delta = frames["changes"][late_lineups.COLUMNS]
    # Keep the original feature width. Only the six report values can move.
    frames["partial"] = early + .25 * (frames["refresh"] - early)
    # A constant multiplier cancels inside the neural training normalization.
    # Saturate large revisions before normalization to change their leverage.
    frames["bounded"] = early.join(np.tanh(delta / pd.Series(SCALES)))
    # Out and uncertain minutes often move in opposite directions when a
    # questionable player is ruled out. Use the change in total minutes at risk.
    frames["gated"] = pd.DataFrame({
        "minutes": np.tanh((delta.late_out + delta.late_uncertain) / 30.),
        "creation": np.tanh(delta.late_creation / 5.),
    })
    return frames


def _gated(rows, news, early, folds):
    """Fit a two-input adjustment separately so quiet games keep the original fit."""
    predictions = early.copy()
    for year in (min(folds) - 1, *folds):
        train, test = split(rows, year)
        a = news.loc[train].to_numpy()
        p = rows.fair[train].to_numpy()
        # One ridge-penalized logistic update at the market prior. No intercept,
        # so the correction is exactly zero when both changes are zero.
        error = rows.loc[train, "Home-Team-Win"].to_numpy() - p
        hessian = (a.T * (p * (1 - p))) @ a
        beta = np.linalg.solve(hessian + 100 * np.eye(a.shape[1]), a.T @ error)
        shift = news.loc[test].to_numpy() @ beta
        idx = news.index[test]
        # First-order probability correction shrinks toward zero in both tails.
        prior = rows.fair.loc[idx].to_numpy()
        predictions.loc[idx] += (shift * prior * (1 - prior))[:, None]
    return predictions.clip(1e-6, 1 - 1e-6)


def fit_members(rows, frames, key, group, folds, early=None, *, count=ensemble.MEMBERS):
    frame = frames[group].loc[rows.index]
    if not rows.index.equals(frame.index) or not rows.index.is_unique:
        raise ValueError("Expected paired neural features in game order")
    if group != "gated":
        return lineup_study.fit_members(rows, frame, "neural", key, group, folds, count=count)
    if early is None:
        early = fit_members(rows, frames, key, "early", folds, count=count)
    return _gated(rows, frame, early, folds)
