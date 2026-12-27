"""Market-anchored moneyline calibration for out-of-fold ensemble forecasts."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from .study import years_for
from .train import FIRST_TEST

# Tilt penalty, weight penalty, weight prior. The last coordinate shrinks
# toward the market (0) or the existing damped model correction (1).
SETTINGS = [*product((20, 100, 500, 1_000_000), (.1, 1, 10), (0,)),
            *product((100, 500), (1, 5, 20), (1,))]
DEFAULT = (500, 20, 1)


def _design(fair, probabilities):
    if (isinstance(fair, pd.Series) and isinstance(probabilities, pd.Series)
            and not fair.index.equals(probabilities.index)):
        raise ValueError("Misaligned fair prices and forecasts")
    market, model = np.asarray(fair, float), np.asarray(probabilities, float)
    if (market.ndim != 1 or market.shape != model.shape
            or not ((market > 0) & (market < 1) & (model >= 0) & (model <= 1)).all()):
        raise ValueError("Expected one fair price and one probability per game")
    # Both corrections reverse sign on a team swap. At zero tilt and model
    # equal to market the local sensitivity is 4 * fair * (1 - fair) * weight.
    return logit(market), np.column_stack([2 * market - 1, 4 * (model - market)])


def fit(fair, probabilities, labels, *, setting=DEFAULT):
    """Learn favorite tilt and a bounded weight on the damped model correction."""
    offset, x = _design(fair, probabilities)
    if isinstance(fair, pd.Series) and isinstance(labels, pd.Series) and not fair.index.equals(labels.index):
        raise ValueError("Misaligned calibration outcomes")
    y = np.asarray(labels, float)
    if y.shape != offset.shape or set(np.unique(y)) != {0., 1.}:
        raise ValueError("Calibration requires aligned binary outcomes of both classes")
    prior = np.array([0., setting[2]])
    penalty = np.array(setting[:2])

    def loss(params):
        z = offset + x @ params
        delta = params - prior
        nll = (np.logaddexp(0, z) - y * z).sum()
        gradient = x.T @ (expit(z) - y) + penalty * delta
        return nll + .5 * (penalty @ delta ** 2), gradient

    result = minimize(loss, prior, jac=True, bounds=[(-.5, .5), (0., 1.)])
    if not result.success:
        raise ValueError(result.message)
    return dict(tilt=float(result.x[0]), weight=float(result.x[1]), games=len(y))


def apply(fair, probabilities, mapping):
    offset, x = _design(fair, probabilities)
    if not (-.5 <= mapping["tilt"] <= .5 and 0 <= mapping["weight"] <= 1):
        raise ValueError("Invalid calibration coefficients")
    return expit(offset + x @ [mapping["tilt"], mapping["weight"]])


def calibrate(rows, members, folds, *, setting=DEFAULT):
    """Use prior out-of-fold seeds only, pooling from 2024 for later refits."""
    folds = tuple(folds)
    if not folds or folds != tuple(sorted(set(folds))):
        raise ValueError("Expected distinct chronological seasons")
    if (not rows.index.is_unique or not members.index.is_unique or not members.columns.is_unique
            or members.empty or not members.index.isin(rows.index).all()
            or not ((members >= 0) & (members <= 1)).to_numpy().all()):
        raise ValueError("Invalid out-of-fold members")
    p = members.mean(axis=1)
    years = years_for(rows[rows.fair.notna()])
    if not p.index.isin(years.dropna().index).all():
        raise ValueError("Missing date or fair price for forecast")
    predictions = []
    for year in folds:
        # Each development season has one calibration season. For evaluation
        # retain that validation block and accumulate completed test seasons.
        start = min(year, FIRST_TEST) - 1
        window = years[years.between(start, year)]
        if window.nunique() != year - start + 1 or not window.index.isin(p.index).all():
            raise ValueError(f"Missing calibration or evaluation forecasts for {year}")
        train = window.index[window < year]
        test = window.index[window == year]
        mapping = fit(rows.fair.loc[train], p.loc[train], rows.loc[train, "Home-Team-Win"], setting=setting)
        estimates = apply(rows.fair.loc[test], p.loc[test], mapping)
        predictions.append(pd.Series(estimates, index=test))
    return pd.concat(predictions)


def development(rows, frames):
    """Compare all settings on identical development games and member fits."""
    from . import lineup_study as study

    rows = rows.loc[years_for(rows) < FIRST_TEST]
    years = years_for(rows)
    records = []
    for family, key in (("xgb", "xgb-3"), ("neural", "n24x8")):
        for group in ("none", "raw", "adjusted"):
            print("Development", family, group, flush=True)
            members = study.fit_members(rows, frames[group].loc[rows.index], family, key, group, study.DEV)
            plain = study.calibrated(rows, members, study.DEV, False)
            for season in study.DEV:
                games = rows.loc[years == season]
                baseline = study.score(games, plain.loc[games.index])
                tail = (games.fair < .2) | (games.fair > .8)
                for setting in SETTINGS:
                    p = calibrate(rows, members, [season], setting=setting)
                    scores = study.score(games, p)
                    error = (p - games["Home-Team-Win"]) * np.sign(.5 - games.fair)
                    records.append(dict(family=family, group=group, season=season,
                                        tilt_penalty=setting[0], weight_penalty=setting[1],
                                        weight_prior=setting[2], frozen=setting == DEFAULT,
                                        gain_vs_plain=baseline["loss"] - scores["loss"],
                                        tail_bias=error[tail].mean(), **scores))
    return pd.DataFrame(records)


def main():
    from . import ROOT, active_units, lineup_study, research

    out = ROOT / "Data/Backtests/underdogs"
    out.mkdir(parents=True, exist_ok=True)
    rows, x = research.frozen()
    details = development(rows, lineup_study.designs(x, active_units.load(rows)))
    # Equal weight per model, feature set, and season. No selection on bets.
    keys = ["tilt_penalty", "weight_penalty", "weight_prior", "frozen"]
    metrics = ["loss", "gain", "gain_vs_plain", "tail_bias", "bets", "units", "capped_units"]
    summary = details.groupby(keys, as_index=False)[metrics].mean().sort_values("loss")
    details.to_csv(out / "development.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
