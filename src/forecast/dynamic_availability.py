"""Two-part minutes forecasts from pregame report and rotation histories.

Each calendar quarter uses only earlier completed quarters for fitting. A
zero-minute outcome includes both injury absences and coach decisions. The
remaining mass is described by conditional minutes and residual spread.
"""
import numpy as np
import pandas as pd
from scipy.special import logit

from src.Players.archive import schedule
from src.Players.identity import team_id
from src.Players.store import DB_PATH
from . import availability, minute_model, study
from .train import FIRST_TEST

KEY = ["Date", "team", "pid"]
COLUMNS = ["dynamic_creation", "dynamic_perimeter", "dynamic_depth",
           "dynamic_uncertainty", "dynamic_lost_minutes", "dynamic_rotation"]
INPUTS = minute_model.FEATURES + [
    "team_gap", "days_since_played", "week_minutes", "history_games", "minute_cap",
    "listed", "lead_minutes", "previous_status", "prior_reports", "team_listing_rate",
    "leg", "rest", "assignment", "illness",
]


def _inputs(players):
    """Lag all report histories, including the team's reporting tendency."""
    x = players.copy()
    by_player = x.groupby("pid", sort=False)
    x["previous_status"] = by_player.status_weight.shift().fillna(-1.)
    x["prior_reports"] = by_player.listed.cumsum() - x.listed.astype(int)
    rates = x.groupby(["team", "Date"]).listed.mean()
    past = rates.groupby(level=0).transform(lambda s: s.shift().rolling(20, min_periods=1).mean())
    x["team_listing_rate"] = past.reindex(pd.MultiIndex.from_frame(x[["team", "Date"]])).fillna(-1.).to_numpy()
    # Match the official PDF's abbreviated and inconsistently spaced reasons.
    reason = x.reason.str.lower().str.replace("injury/illness", "", regex=False)
    x["leg"] = reason.str.contains("leg|knee|ankle|foot|hip|calf|hamstring|achilles|quad|groin|thigh|toe")
    x["rest"] = reason.str.contains("rest|management|conditioning|return")
    x["assignment"] = reason.str.contains("league|two.way|assignment")
    x["illness"] = reason.str.contains("illness|flu|viral|infection")
    return x[INPUTS].to_numpy(float)


def _prior(status, actual, train):
    """Start the classifier at earlier participation rates, smoothed by ten reports."""
    probability = np.full(len(status), .75)
    for weight in (.25, .5, .9):
        group = status == weight
        past = group & train
        probability[group] = ((actual[past] > 0).sum() + 10 * weight) / (past.sum() + 10)
    return logit(probability)


def _predict(x, actual, train, test):
    """Estimate P(minutes>0), E[minutes|play], and conditional residual SD."""
    import xgboost as xgb

    def fit(mask, target, base=None, **options):
        data = xgb.DMatrix(x[mask], label=target, nthread=1, base_margin=base)
        return xgb.train(dict(minute_model.PARAMS, **options), data,
                         num_boost_round=minute_model.ROUNDS)

    prior = _prior(x[:, INPUTS.index("status_weight")], actual, train)
    classifier = fit(train, actual[train] > 0, prior[train], objective="binary:logistic", base_score=.75)
    active = train & (actual > 0)
    regressor = fit(active, actual[active], base_score=20.)
    probability = classifier.inplace_predict(x[test], base_margin=prior[test])
    minutes = regressor.inplace_predict(x[test]).clip(0.1, 48)
    # Pool training residuals in six rotation bands with a global prior.
    fitted = regressor.inplace_predict(x[active])
    mse = (actual[active] - fitted) ** 2
    bands = np.arange(8, 48, 8)
    ids = np.digitize(fitted, bands)
    variance = (np.bincount(ids, weights=mse, minlength=6) + 50 * mse.mean()) / (
        np.bincount(ids, minlength=6) + 50)
    return probability, minutes, np.sqrt(variance[np.digitize(minutes, bands)])


def _balance(players, probability, conditional, spread):
    """Enforce regulation team minutes, hard outs and announced limits."""
    caps = players.minute_cap.to_numpy(float)
    available = (players.status_weight.to_numpy(float) > 0) & (caps > 0)
    probability = np.where(available, probability, 0.)
    minutes = np.zeros(len(players))
    for key, idx in players.groupby(["Date", "team"], sort=False).indices.items():
        p = probability[idx]
        cap = caps[idx]
        missing = 240 - p @ cap
        if missing > 1e-7:
            # Shrink probabilities toward participation only if 240 minutes
            # would otherwise be impossible, keeping confirmed outs at zero.
            room = available[idx] - p
            if room @ cap < missing - 1e-7:
                raise ValueError(f"Insufficient minutes for {key}")
            p += room * min(1., missing / (room @ cap))
            probability[idx] = p
        projected = availability.allocate(p * conditional[idx], p * cap)
        if projected is None:
            raise ValueError(f"Cannot allocate 240 expected minutes for {key}")
        minutes[idx] = projected
    mean = np.divide(minutes, probability, out=np.zeros_like(minutes), where=probability > 0)
    mean = np.minimum(caps, mean)
    # Conditional variance cannot exceed the bound for support [0, cap].
    sd = np.minimum(spread, np.sqrt(mean * (caps - mean)))
    variance = probability * (sd ** 2 + (1 - probability) * mean ** 2)
    result = players[KEY + ["baseline", "adjusted", "creation", "perimeter", "minute_cap", "status_weight"]]
    return result.assign(play_probability=probability, conditional_minutes=mean, conditional_sd=sd,
                         minutes=minutes, minute_sd=np.sqrt(variance))


def distributions(players, first=None):
    """Fit expanding folds and omit outcome fields from all returned forecasts."""
    if players.empty or players.duplicated(KEY).any() or players[KEY].isna().any().any():
        raise ValueError("Expected unique nonempty pregame player records")
    players = players.sort_values(KEY)
    x = _inputs(players)
    if not np.isfinite(x).all() or not players.minute_cap.between(0, 48).all():
        raise ValueError("Invalid pregame player inputs")
    quarter = pd.to_datetime(players.Date).dt.to_period("Q")
    actual = players.actual.to_numpy(float)
    known = np.isfinite(actual) & (players.status_weight.to_numpy() > 0)
    # The cold start uses pregame appearance frequency and report assumptions.
    p = (players.status_weight * players.appearances / players.history_games).to_numpy()
    mean = (players.average * players.history_games / players.appearances).to_numpy()
    sd = players.variability.to_numpy(float, copy=True)
    selected = (players.Date >= (first or players.Date.min())).to_numpy()
    for fold in quarter[selected].unique():
        train = (quarter < fold).to_numpy() & known
        if train.sum() < 200 or (actual[train] > 0).sum() < 100:
            continue
        test = (quarter == fold).to_numpy() & selected
        p[test], mean[test], sd[test] = _predict(x, actual, train, test)
    return _balance(players[selected], p[selected], mean[selected], sd[selected])


def evaluate(forecasts, players, rotations):
    """Score verified rotations, including unanticipated minutes at zero forecast."""
    keys = ["Date", "team"]
    known = forecasts.merge(players[KEY + ["actual"]], on=KEY, validate="one_to_one").dropna()
    known = known[study.years_for(known) >= FIRST_TEST]
    results = []
    if known.empty:
        return pd.DataFrame()
    for period, sample in [*known.groupby(study.years_for(known)), ("all", known)]:
        teams = sample[keys].drop_duplicates().merge(rotations, on=keys, validate="one_to_one")
        n = teams.players.sum()
        # The report baseline already includes each unanticipated player's
        # minutes. Replace its error on the subset with known projections.
        delta = (sample.actual - sample.minutes).abs() - (sample.actual - sample.adjusted).abs()
        uncertain = sample[sample.status_weight.between(.25, .9)]
        played = uncertain.actual > 0
        strata = {}
        for name in ("DOUBTFUL", "QUESTIONABLE", "PROBABLE"):
            status = uncertain[uncertain.status_weight == availability.WEIGHTS[name]]
            strata[name.lower() + "_count"] = len(status)
            strata[name.lower() + "_forecast"] = status.play_probability.mean()
            strata[name.lower() + "_played"] = (status.actual > 0).mean()
        results.append(dict(period=period, teams=len(teams), player_games=n,
                            baseline_mae=teams.baseline_error.sum() / n,
                            report_mae=teams.adjusted_error.sum() / n,
                            dynamic_mae=(teams.adjusted_error.sum() + delta.sum()) / n,
                            uncertain_players=len(uncertain),
                            report_brier=((uncertain.status_weight - played) ** 2).mean(),
                            dynamic_brier=((uncertain.play_probability - played) ** 2).mean(), **strata))
    return pd.DataFrame(results)


def build_distributions(games, path=DB_PATH, observed=None, *, evaluation_file=None):
    """Use all prior scheduled reports, including games without archived odds.

    Historical research uses publication times. Live runs additionally limit
    both historical training data and the current slate to actual receipts.
    """
    slate = schedule()
    slate = slate[~slate[["Home", "Away"]].eq("To be announced").any(axis=1)]
    prior = slate[slate.Date <= games.Date.max()] if observed is None else slate[slate.Date < games.Date.min()]
    _, _, rotations, players = availability.build_reports(prior, slate, path, path, received_by=observed)
    if observed is not None:
        _, _, _, current = availability.build_reports(games, games, path, path,
                                                       observed=observed, projected=True)
        players = pd.concat([players, current], ignore_index=True)
    result = distributions(players, first=games.Date.min())
    wanted = pd.concat([games.Date.to_frame().assign(team=games[side].map(team_id))
                        for side in ("Home", "Away")], ignore_index=True)
    result = result.merge(wanted, on=["Date", "team"], validate="many_to_one")
    if evaluation_file is not None:
        evaluate(result, players, rotations).to_csv(evaluation_file, index=False)
    return result


def aggregate(games, players):
    """Return game-level differences and sums for both model families."""
    delta = players.minutes - players.baseline
    values = pd.DataFrame(dict(
        dynamic_creation=delta * players.creation,
        dynamic_perimeter=delta * players.perimeter,
        dynamic_depth=delta.where(players.baseline < 20, 0.),
        dynamic_uncertainty=players.minute_sd,
        dynamic_lost_minutes=(1 - players.play_probability) * players.baseline,
        dynamic_rotation=players.play_probability,
    ))
    teams = values.groupby([players.Date, players.team]).sum()

    def side(name):
        keys = pd.MultiIndex.from_arrays([games.Date, games[name].map(team_id)])
        rows = teams.reindex(keys)
        if rows.isna().any().any():
            raise ValueError("Missing dynamic team projection")
        return rows.set_axis(games.index)

    home, away = side("Home"), side("Away")
    return pd.concat([home - away, (home + away).add_suffix("_sum")], axis=1)


def build_dynamic(games, path=DB_PATH, observed=None):
    return aggregate(games, build_distributions(games, path, observed))
