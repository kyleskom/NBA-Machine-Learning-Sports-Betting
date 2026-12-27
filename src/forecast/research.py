"""Offline comparisons against the market. No live model or paper ledger writes."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from src.Players.store import DB_PATH
from src.markets import intelligence
from . import (ROOT, accuracy, dynamic_availability, ensemble, injuries, lineups, margins, player_models,
               simulation, study, tuning)
from .features import market_probability
from .train import FIRST_TEST, KEY, historical, split

CONTEXT = KEY + ["cutoff", "tip", "Sportsbook", "ML_Home", "ML_Away", "fair",
                 "OU", "OverOdds", "UnderOdds", "Home-Team-Win", "Score"]
ARCHIVE = ROOT / "Data/market-study.csv.gz"


def frozen(path=ARCHIVE):
    """Reproduce a research fit without the raw player, injury or market databases."""
    frame = pd.read_csv(path, float_precision="round_trip")
    rows = frame[CONTEXT]
    features = frame.drop(columns=CONTEXT)
    fair = [market_probability(h, a) for h, a in zip(rows.ML_Home, rows.ML_Away, strict=True)]
    if (not np.allclose(fair, rows.fair) or not rows["Home-Team-Win"].isin([0, 1]).all()
            or rows.duplicated(KEY).any() or not rows.Date.is_monotonic_increasing
            or not (pd.to_datetime(rows.cutoff, utc=True) < pd.to_datetime(rows.tip, utc=True)).all()
            or not np.isfinite(features.to_numpy(float)).all()
            or not np.allclose(logit(rows.fair), features.market)
            or not np.array_equal(rows.OU, features.line)):
        raise ValueError("Invalid frozen game archive")
    return rows, features


def prepare(rows, out, *, v2=None):
    """Generate the independent basketball simulation before looking at any prices."""
    out.mkdir(exist_ok=True, parents=True)
    rows = rows.sort_values(KEY).reset_index(drop=True)
    if v2 is None:
        rows, audit, _ = study.reconcile(rows, DB_PATH)
    else:
        rows, audit = v2.prepare(rows, labels=True)
        rows = rows.reset_index(drop=True)
    audit.to_csv(out / "score-audit.csv", index=False)
    print("Projecting player availability", flush=True)
    players = dynamic_availability.build_distributions(rows, evaluation_file=out / "minute-evaluation.csv")
    dynamic = dynamic_availability.aggregate(rows, players)
    players.to_csv(out / "players.csv", index=False)
    print(f"Simulating {len(rows):,} games with {simulation.DRAWS:,} draws each", flush=True)
    simulated = simulation.build(rows, players)
    rows[KEY].join(simulated).to_csv(out / "simulation.csv", index=False)
    x = injuries.inputs(rows, rows).join(player_models.history(rows))
    return rows, pd.concat([x, dynamic, simulated], axis=1)


def design(rows, x, out, lineup_snapshot):
    stints = lineups.build_lineups(rows, observed=lineup_snapshot)
    (out / "lineup-cutoff.txt").write_text(lineup_snapshot.isoformat() + "\n")
    market = intelligence.build_intelligence(rows)
    matrix = pd.concat([x, stints, market], axis=1)
    if (not matrix.index.equals(rows.index) or matrix.columns.duplicated().any()
            or not np.isfinite(matrix.to_numpy(float)).all()):
        raise ValueError("Incomplete research features")
    rows[KEY + ["cutoff", "tip"]].join(matrix).to_csv(out / "features.csv", index=False)
    rows[CONTEXT].join(matrix).to_csv(out / ARCHIVE.name, index=False, compression={"method": "gzip", "mtime": 0})
    print("Games with observed inputs by season", flush=True)
    covered = matrix[["lineup_covered", "consensus_books", "velocity_books",
                      "volatility_books", "reaction_books"]].gt(0)
    print(covered.groupby(study.years_for(rows)).sum().to_string(), flush=True)
    return matrix


def groups(task):
    money = task == "moneyline"
    lineup = lineups.LINEUP_DIFF if money else lineups.LINEUP_SUM
    return {
        "Availability": [c if money else c + "_sum" for c in dynamic_availability.COLUMNS],
        "Simulation": simulation.SIDE if money else simulation.TOTAL + ["sim_over"],
        "Lineups": ["lineup_covered", *lineup],
        "Quotes": intelligence.COLUMNS + player_models.MOVEMENT,
    }


def forecasts(rows, x, task, family, folds, *, stress=False):
    """Test one addition at a time, then all together. Freeze both engines in advance."""
    y, offset, eligible = tuning.inputs(rows, x, task)
    engine, key = margins.ENGINES[family]
    params = engine.CONFIGS[key]
    base = player_models.columns(task)["impact"]
    blocks = groups(task)
    extra = sum(blocks.values(), [])
    optional = blocks["Lineups"] + blocks["Quotes"]
    seen = set(ensemble.supported(x[optional], split(rows, max(folds))[0] & eligible, optional))

    def estimate(names, initial=offset, regression=False):
        def fit(a, labels, b, train_base, test_base, settings, save=None):
            result = engine.predict_variant(a, labels, b, train_base, test_base, settings,
                                            regression=regression)
            # Squared-error residuals are additive to probability, not log odds.
            return np.clip(result, 1e-6, 1 - 1e-6) if regression else result

        members = ensemble.member_predictions(rows, x[names], (y, initial, eligible), folds,
                                              params, fit, optional=optional,
                                              validation_year=min(folds) - 1)
        p, _ = ensemble.walk_forward(rows, y, members.mean(axis=1), folds)
        return p, members

    if task == "moneyline":
        if not stress:
            independent = [c for c in base if c not in ("market", "market_tail")]
            independent += [c for c in extra if c not in blocks["Quotes"]]
            yield "Independent", estimate(independent, logit(x.sim_home))
        if seen.intersection(blocks["Lineups"]):
            without = [c for c in base + extra if c not in blocks["Lineups"]]
            yield "Market error without lineups", estimate(without, rows.fair, regression=True)
        yield "Market error", estimate(base + extra, rows.fair, regression=True)
        if stress:
            return
    yield "Previous", estimate(base + player_models.MOVEMENT)
    for group, cols in blocks.items():
        if group in ("Quotes", "Lineups") and not seen.intersection(cols):
            continue
        yield group, estimate(base + cols + ([] if group == "Quotes" else player_models.MOVEMENT))
    yield "Combined", estimate(base + extra)


def earlier_seasons(rows, x, out):
    """Retrospective sensitivity only. These seasons informed the original model settings."""
    seasons = study.years_for(rows)
    results, predictions = [], []
    for year in range(FIRST_TEST - 2, FIRST_TEST):
        if not ((seasons < year - 1).any() and (seasons == year - 1).any() and (seasons == year).any()):
            continue
        for family in player_models.FAMILIES:
            for level, (p, _) in forecasts(rows, x, "moneyline", family, [year], stress=True):
                label = dict(task="moneyline", family=family, key=family, features=level)
                result, detail = player_models._evaluate(rows, rows["Home-Team-Win"], p, "moneyline", label)
                results.append(dict(period=year, **result))
                predictions.append(detail)
    if results:
        frame = pd.DataFrame(results)
        frame.to_csv(out / "earlier.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(out / "earlier-predictions.csv", index=False)
        print("Earlier development seasons")
        print(frame[["period", "family", "features", "games", "bets", "wins", "units", "roi"]].to_string(index=False))


def compare(rows, x, out, *, replay=False):
    out.mkdir(exist_ok=True, parents=True)
    results, predictions, stability = [], [], []
    for task in ("moneyline", "total"):
        y, _, eligible = tuning.inputs(rows, x, task)
        years = study.years_for(rows)
        folds = sorted(years[eligible & (years >= FIRST_TEST)].unique())
        if not folds:
            raise ValueError("No eligible test season")
        held = eligible & years.isin(folds)
        money = task == "moneyline"

        def record(family, level, p):
            if not rows.index[held].equals(p.index):
                raise ValueError("Models must score identical games in chronological order")
            label = dict(task=task, family=family, key=family, features=level)
            player_models._record(rows, y, p, label, results, predictions)
            if money:
                results[-1].update(accuracy.paired(y[held], rows.fair[held], p, rows.Date[held]))

        record("control", "Market" if money else "Coin",
               rows.fair[held] if money else pd.Series(.5, index=rows.index[held]))
        record("control", "Simulation", x.loc[held, "sim_home" if money else "sim_over"])
        for family in player_models.FAMILIES:
            print(task, family, flush=True)
            for level, (p, members) in forecasts(rows, x, task, family, folds):
                record(family, level, p)
                if money and level in ("Combined", "Market error", "Market error without lineups", "Independent"):
                    stability.extend(ensemble.stability(rows, y, members, folds,
                                                       dict(family=family, features=level)))
    # Closing receipts only grade moneyline decisions already made.
    closing = intelligence.closing_value(rows, path=None) if replay else intelligence.closing_value(rows)
    details = pd.concat(predictions).join(closing)
    details.loc[details.task != "moneyline", intelligence.CLOSING] = np.nan
    details["clv"] = np.where(details.side == "home", details.clv_home,
                              np.where(details.side == "away", details.clv_away, np.nan))
    details.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "stability.csv", index=False)
    report = pd.DataFrame(results)
    report.to_csv(out / "evaluation.csv", index=False)
    print(report.loc[report.period == "all", ["task", "family", "features", "games", "accuracy",
        "log_loss", "priced_games", "bets", "units", "roi", "without_best", "capped_stressed"]]
          .to_string(index=False, na_rep="—"), flush=True)
    print(f"Selections with a closing benchmark: {details.clv.count()}")
    earlier_seasons(rows, x, out)
    print(out)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--frozen", action="store_true", help="Refit on the bundled research snapshot offline")
    source.add_argument("--lineup-snapshot", type=datetime.fromisoformat, default=datetime.now(timezone.utc),
                        help="Freeze lineup archive receipts as of this timezone-aware timestamp")
    args = parser.parse_args()
    out = args.out or ROOT / "Data/Backtests" / ("market-replay" if args.frozen else "market-study")
    if args.frozen:
        return compare(*frozen(), out, replay=True)
    if args.lineup_snapshot.utcoffset() is None:
        parser.error("Include a timezone in the lineup snapshot")
    rows, x = prepare(injuries.attach(historical()[0]), out)
    compare(rows, design(rows, x, out, args.lineup_snapshot), out)


if __name__ == "__main__":
    main()
