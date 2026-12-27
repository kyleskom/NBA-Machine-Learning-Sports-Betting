"""Read-only checks of the deployed forecast and the closing study's saved decisions."""
from datetime import date
import json
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd

from . import late_lineups, lineup_study, research, study, train


ARM = ["cohort", "family", "inputs", "calibration"]
TOLERANCE = 1e-9


def _check_json(saved, rebuilt, field):
    """Keep dates, schema and hashes exact while tolerating numerical solver noise."""
    if isinstance(saved, dict) and isinstance(rebuilt, dict) and saved.keys() == rebuilt.keys():
        for key in saved:
            _check_json(saved[key], rebuilt[key], f"{field}.{key}")
    elif isinstance(saved, list) and isinstance(rebuilt, (tuple, list)) and len(saved) == len(rebuilt):
        for i, (left, right) in enumerate(zip(saved, rebuilt)):
            _check_json(left, right, f"{field}[{i}]")
    elif isinstance(saved, float) and isinstance(rebuilt, (float, int)):
        if not isclose(saved, rebuilt, abs_tol=TOLERANCE, rel_tol=TOLERANCE):
            raise ValueError(f"{field}: saved {saved}, replayed {rebuilt}")
    elif saved != rebuilt:
        raise ValueError(f"{field}: saved value or schema differs from replay")


def _check_rows(saved, rebuilt, label):
    try:
        pd.testing.assert_frame_equal(saved.reset_index(drop=True), rebuilt.reset_index(drop=True),
                                      check_dtype=False, rtol=TOLERANCE, atol=TOLERANCE)
    except AssertionError as error:
        raise ValueError(f"{label}: {str(error).splitlines()[0]}") from error


def _default(root):
    model = json.loads((root / "Models/forecast.json").read_text())
    evaluation = json.loads((root / "Models/evaluation.json").read_text())
    rows, skipped = train.historical(root / "Data")
    # Deployment stops at the saved training cutoff. Later evaluation games stay in their folds.
    bundle, report, predictions = train.train(rows, skipped, date.fromisoformat(model["through"]))
    _check_json(model, bundle, "forecast.json")
    _check_json(evaluation, report, "evaluation.json")
    path = root / "Data/Backtests/forecast/predictions.csv"
    gaps = ["Archived prices lack verified pregame observation times."]
    if path.is_file():
        _check_rows(pd.read_csv(path, float_precision="round_trip"), predictions, path.name)
        status = "verified"
    else:
        status = "unavailable"
        gaps.append("No local predictions.csv for a row-level comparison.")
    tests = {year: {k: fold[k] for k in ("start", "end", "train_end", "moneyline", "market", "paper")}
             for year, fold in report["tests"].items()}
    summary = dict(status="verified", training_start=rows.Date.min(), through=bundle["through"],
                   training_games=bundle["moneyline"]["games"], predictions=status, tests=tests, gaps=gaps)
    return summary, predictions


def _probabilities(ledger, arm):
    # The original XGBoost Platt path computed the away complement in single precision.
    family, _, calibration = arm
    dtype = "float32" if family == "xgb" and calibration == "platt" else float
    return ledger["probability"].astype(dtype)


def _rescore(rows, covered, decisions):
    """Recompute the policy and each reported period on its own archived game sequence."""
    periods = lineup_study.DEV + lineup_study.TEST
    eligible = study.years_for(rows).isin(periods)
    cohorts = {"all": rows[eligible], "paired": rows[eligible & covered]}
    columns = train.KEY + ["ML_Home", "ML_Away", "fair", "Home-Team-Win"]
    records = []
    for arm, saved in decisions.groupby(ARM, dropna=False):
        sample = cohorts[arm[0]][columns].reset_index(drop=True).astype({"ML_Home": float, "ML_Away": float})
        saved = saved.reset_index(drop=True)
        _check_rows(saved[columns], sample, f"{arm} games")
        p = _probabilities(saved, arm[1:])
        tickets = study.policy(sample, p)
        _check_rows(saved[tickets.columns], tickets, f"{arm} decisions")
        seasons = study.years_for(sample)
        for period in (*periods, "later"):
            later = period == "later"
            forecasts = p[seasons.isin(lineup_study.TEST) if later else seasons.eq(period)]
            stats = lineup_study.score(sample, forecasts, draws=5000 if later else 0)
            brier = train.metrics(sample.loc[forecasts.index, "Home-Team-Win"], forecasts)["brier"]
            records.append(dict(zip(ARM, arm), period=str(period), brier=brier, **stats))
    return pd.DataFrame(records)


def _matched(default, archive, decisions):
    """Compare later moneylines only. An unnamed price match cannot verify book access."""
    joined = default.merge(archive, on=train.KEY, validate="one_to_one", suffixes=("", "_archive"))
    prices = (joined.ML_Home.astype(float).eq(joined.ML_Home_archive.astype(float)) &
              joined.ML_Away.astype(float).eq(joined.ML_Away_archive.astype(float)))
    books = joined.Sportsbook.fillna("").eq(joined.Sportsbook_archive.fillna(""))
    winners = joined["Home-Team-Win"].eq(joined["Home-Team-Win_archive"])
    sample = joined[prices & books & winners]
    result = dict(default_only=len(default) - len(joined), closing_only=len(archive) - len(joined),
                  price_mismatch=int((~prices).sum()), book_mismatch=int((prices & ~books).sum()),
                  winner_mismatch=int((prices & books & ~winners).sum()), matched=len(sample),
                  named_books=sample.Sportsbook.value_counts().to_dict(),
                  unnamed_books=int(sample.Sportsbook.isna().sum()),
                  different_totals=int(sample.Score.ne(sample.Score_archive).sum()),
                  policy_compatible=None)
    if sample.empty:
        return dict(result, reason="No matched games.")
    result.update(start=sample.Date.min(), end=sample.Date.max(), dates=sample.Date.nunique())
    if decisions is None or decisions.empty:
        return dict(result, reason="Missing saved decisions.")
    # Require every arm to reproduce its raw picks and payouts under the default policy.
    # The separate capped and haircut scenarios use different rules and are excluded.
    metrics = {}
    for arm, ledger in decisions.groupby(ARM[1:]):
        matched = sample[train.KEY].merge(ledger, on=train.KEY, how="left", validate="one_to_one")
        p = _probabilities(matched, arm)
        sim, sides, units = train.simulate(matched, p)
        if sides != matched.pick.tolist() or not np.allclose(units, matched.units, atol=TOLERANCE, rtol=0):
            return dict(result, policy_compatible=False, reason=f"Default picks or payouts differ for {arm}.")
        metrics["/".join(arm)] = dict(**train.metrics(matched["Home-Team-Win"], p),
                                      bets=sim["bets"], units=sim["units"])
    metrics["default"] = dict(**train.metrics(sample["Home-Team-Win"], sample.home_probability),
                              bets=int(sample.side.ne("pass").sum()), units=float(sample.units.sum()))
    metrics["market"] = train.metrics(sample["Home-Team-Win"], sample.fair)
    return dict(result, policy_compatible=True, metrics=metrics)


def _closing_study(root, default):
    path = root / "Data/Backtests/closing-study/decisions.csv"
    rows, _ = research.frozen(root / "Data/market-study.csv.gz")
    covered = late_lineups.load(rows, root / "Data/history/late-lineups.csv.gz").late_covered.eq(1)
    decisions = None
    result = dict(status="unavailable", gaps=["Missing local closing-study/decisions.csv."])
    if path.is_file():
        decisions = pd.read_csv(path, float_precision="round_trip")
        report = pd.read_csv(root / "docs/closing-study/evaluation.csv", float_precision="round_trip")
        scores = _rescore(rows, covered, decisions)
        keys = ARM + ["period"]
        _check_rows(report.sort_values(keys), scores.sort_values(keys), "closing-study/evaluation.csv")
        result = dict(status="verified", decision_rows=len(decisions), comparisons=len(scores),
                      gaps=["Replayed saved probabilities without refitting tree or neural models.",
                            "Untimed historical prices cannot establish fills or closing-line value."])
    later = study.years_for(rows).isin(lineup_study.TEST)
    result["cohorts"] = {
        name: _matched(default, rows[mask], decisions[decisions.cohort.eq(name)] if decisions is not None else None)
        for name, mask in (("all", later), ("paired", later & covered))}
    return result


def verify_replays(root: Path) -> dict:
    """Verify tracked results in memory, checking optional local ledgers when present."""
    root = root.resolve()
    try:
        default, predictions = _default(root)
        return dict(default=default, closing_study=_closing_study(root, predictions))
    except KeyError as error:
        raise ValueError(f"Invalid replay input or missing field: {error}") from error
