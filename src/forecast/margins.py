"""Home points minus away points. Archived lines alone never establish a payout."""
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri

from src.markets.movement import spread_prices
from src.Utils.Data_Validation import canonical_team, read_table, selected_odds_tables, table_names
from src.Utils.Expected_Value import net_odds
from . import ODDS, ensemble, neural, study, trees
from .train import FIRST_TEST, KEY, MIN_EDGE, split

# The fixed study baseline is 12 * probit(no-vig home probability) points.
# Fit squared error in units of 12 points, with a linear output in both families.
SCALE = 12.
ENGINES = {"xgb": (trees, "xgb-3"), "neural": (neural, "n24x8")}


def _offset(x):
    return ndtri(expit(x.market.to_numpy(float)))


def _fit(train, margins, held, family, seeds, dest=None):
    engine, key = ENGINES[family]
    inputs = (train.to_numpy(float), margins.to_numpy(float) / SCALE, held.to_numpy(float),
              _offset(train), _offset(held))
    members = [engine.predict_variant(*inputs, dict(engine.CONFIGS[key], seed=seed),
                                      save=dest / str(seed) if dest else None, regression=True)
               for seed in seeds]
    return SCALE * np.mean(members, axis=0)


def predict(x, family, manifest, directory):
    """Replay a fitted point-margin ensemble on the same feature schema."""
    spec = manifest["models"][family]["margin"]
    frame = x[spec["columns"]]
    path = directory / manifest["data_sha256"] / family / "margin"
    engine, _ = ENGINES[family]
    values, base = frame.to_numpy(float), _offset(frame)
    members = [engine.predict_saved(values, base, path / str(seed), regression=True) for seed in spec["seeds"]]
    return SCALE * np.mean(members, axis=0)


def _lines(rows):
    """The legacy Spread column stores the away handicap, positive for home favorites."""
    if "Spread" in rows:
        return study.signed_line(rows)
    with closing(sqlite3.connect(ODDS.as_uri() + "?mode=ro", uri=True)) as db:
        quotes = pd.concat([read_table(db, name)[KEY + ["Spread"]]
                            for name in selected_odds_tables(table_names(db))])
    for side in ("Home", "Away"):
        quotes[side] = quotes[side].map(canonical_team)
    quotes = quotes[quotes.Date.isin(rows.Date)]
    return study.signed_line(rows.join(quotes.set_index(KEY), on=KEY, validate="one_to_one"))


def _cover(predicted, line, errors):
    """Integrate earlier out-of-fold errors, reserving pushes at integer handicaps."""
    errors, line = np.asarray(errors), float(line)
    if (errors.ndim != 1 or not errors.size or not np.isfinite(errors).all()
            or not np.isfinite(predicted) or not (2 * line).is_integer()):
        raise ValueError("Expected finite margin errors, prediction and half-point spread")
    edge = predicted + line + errors
    if line.is_integer():
        home, away = np.count_nonzero(edge > .5), np.count_nonzero(edge < -.5)
    else:
        # A tied continuous estimate must not produce a push at a half line.
        home = np.count_nonzero(edge > 0) + .5 * np.count_nonzero(edge == 0)
        away = len(edge) - home
    return dict(home_cover=home / len(edge), away_cover=away / len(edge), push=(len(edge) - home - away) / len(edge))


def cover(predicted, home_handicap, family, manifest):
    """Unconditional home cover, away cover and push probabilities."""
    return _cover(predicted, home_handicap, manifest["models"][family]["margin"]["errors"])


def _ticket(row, predicted, errors):
    line = row.SpreadHome
    probs = _cover(predicted, line, errors)
    home, away = probs["home_cover"], probs["away_cover"]
    hp, ap = net_odds(row.SpreadHomeOdds), net_odds(row.SpreadAwayOdds)
    ev, side = max((home * hp - away, "home"), (away * ap - home, "away"))
    actual = row.Win_Margin + line
    if ev < MIN_EDGE:
        return "pass", ev, 0.
    if actual == 0:
        return side, ev, 0.
    payout = hp if side == "home" else ap
    return side, ev, payout if (actual > 0) == (side == "home") else -1.


def _summary(games, family, period):
    error = games.predicted - games.Win_Margin
    actual = games.Win_Margin - games.archived_line
    lean = games.predicted - games.archived_line
    decided = actual.notna() & (actual != 0) & (lean != 0)
    bets = games.side.isin(["home", "away"])
    return dict(family=family, period=period, games=len(games), mae=error.abs().mean(),
                rmse=np.sqrt((error ** 2).mean()), market_mae=(games.market_margin - games.Win_Margin).abs().mean(),
                archived_lines=actual.count(), line_mae=actual.abs().mean(), ats_graded=int(decided.sum()),
                ats_accuracy=(actual[decided] * lean[decided] > 0).mean(),
                priced_games=int(games.side.notna().sum()), bets=int(bets.sum()),
                units=games.units.sum(min_count=1), roi=games.loc[bets, "units"].mean())


def compare(rows, x, through, out, manifest, names):
    """Fit prior seasons, learn cover errors from earlier folds and score later slates."""
    if not rows.index.equals(x.index) or not rows.index.is_unique or rows.duplicated(KEY).any():
        raise ValueError("Misaligned or duplicate margin games")
    y = rows.Win_Margin
    if not np.isfinite(y).all() or (y == 0).any() or (y % 1 != 0).any():
        raise ValueError("Point-margin regression requires settled NBA scores")
    matrix = x[names]
    games = rows[KEY + ["Win_Margin"]].assign(archived_line=_lines(rows), market_margin=SCALE * _offset(x))
    games = games.join(spread_prices(rows))
    # Reprice the model using the moneyline from the same book and observation,
    # never the untimed historical quote, before grading a verified spread.
    quoted = games[["SpreadHome", "SpreadHomeOdds", "SpreadAwayOdds", "SpreadFair"]].notna().all(axis=1)
    priced = matrix[quoted].copy()
    priced["market"] = logit(games.loc[quoted, "SpreadFair"])
    priced["market_tail"] = priced.market * priced.market.abs()
    use = rows.Date <= through.isoformat()
    results, predictions = [], []
    for family, (engine, key) in ENGINES.items():
        first = engine.CONFIGS[key]["seed"]
        seeds = list(range(first, first + ensemble.MEMBERS))
        errors, calibration, folds = [], [], []
        for year in range(FIRST_TEST - 1, int(rows.Date.max()[:4]) + 1):
            past, test = split(rows, year)
            if not test.any():
                continue
            sample = games[test].copy()
            replay = priced.loc[priced.index.intersection(sample.index)]
            held = pd.concat([matrix[test], replay])
            scores = _fit(matrix[past], y[past], held, family, seeds)
            sample["predicted"] = scores[:len(sample)]
            if year >= FIRST_TEST:
                if not errors:
                    raise ValueError("Missing prior season for spread calibration")
                sample = sample.assign(side=None, ev=np.nan, units=np.nan, repriced=np.nan)
                prior = np.asarray(errors)
                for idx, margin in zip(replay.index, scores[len(sample):], strict=True):
                    sample.at[idx, "repriced"] = margin
                    sample.loc[idx, ["side", "ev", "units"]] = _ticket(sample.loc[idx], margin, prior)
                results.append(_summary(sample, family, year))
                folds.append(sample.assign(family=family, train_end=rows.Date[past].max()))
            residual = sample.Win_Margin - sample.predicted
            errors.extend(residual)
            calibration.extend(residual[sample.Date <= through.isoformat()])
        if not folds or not calibration:
            raise ValueError("Need validation before the deployment cutoff and later margin test games")
        held = pd.concat(folds)
        predictions.append(held)
        results.append(_summary(held, family, "all"))
        dest = out / manifest["data_sha256"] / family / "margin"
        _fit(matrix[use], y[use], matrix[use].tail(8), family, seeds, dest)
        manifest["models"][family]["margin"] = dict(columns=names, key=key, seeds=seeds, games=int(use.sum()),
                                                    errors=sorted(calibration))
    report = pd.DataFrame(results)
    report.to_csv(out / "margin-evaluation.csv", index=False)
    pd.concat(predictions).to_csv(out / "margin-predictions.csv", index=False)
    print(report[report.period == "all"].to_string(index=False, na_rep="—"))
    return report
