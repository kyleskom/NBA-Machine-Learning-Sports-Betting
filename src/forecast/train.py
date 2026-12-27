"""Rebuild the frozen forecast and walk-forward report from local databases."""
import argparse
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.Utils.Data_Validation import (
    canonical_team, read_table, selected_odds_tables, table_names, validate_games,
)
from src.Utils.Expected_Value import edge, net_odds
from . import BUNDLE, ODDS, ROOT, EASTERN, INJURY_BUNDLE
from .features import build, market_probability
from .model import fit, predict

KEY = ["Date", "Home", "Away"]
MIN_EDGE = 0.02
VALIDATION = (2022, 2023, 2024)
FIRST_TEST = 2025


def historical(data_dir=ODDS.parent):
    def connect(name):
        return sqlite3.connect((data_dir / name).as_uri() + "?mode=ro", uri=True)

    with connect("dataset.sqlite") as con:
        games = read_table(con, "dataset_pregame")
    if "SnapshotDate" not in games or validate_games(games, "pregame", dataset=True):
        raise ValueError("Rebuild and validate dataset_pregame before training")
    games = games.rename(columns={"TEAM_NAME": "Home", "TEAM_NAME.1": "Away"})
    with connect("OddsData.sqlite") as con:
        quotes = pd.concat([read_table(con, t) for t in selected_odds_tables(table_names(con))])
    for frame in (games, quotes):
        for team in ("Home", "Away"):
            frame[team] = frame[team].map(canonical_team)
    quotes = quotes[quotes.Date.isin(games.Date)]
    optional = ["Sportsbook", "OverOdds", "UnderOdds"]
    columns = KEY + ["ML_Home", "ML_Away", "Win_Margin", "Points", "OU"] + optional
    merged = games.merge(quotes.reindex(columns=columns), on=KEY, how="left",
                         validate="one_to_one", suffixes=("", "_source"))
    if not ((merged.Score == merged.Points) & (merged.OU == merged.OU_source)
            & (merged["Home-Team-Win"] == (merged.Win_Margin > 0))).all():
        raise ValueError("Stale or inconsistent outcome/quote join")
    merged["fair"] = [market_probability(h, a) for h, a in zip(merged.ML_Home, merged.ML_Away)]
    clean = merged[merged.fair.notna()].sort_values(KEY).reset_index(drop=True)
    return clean, len(merged) - len(clean)


def clip_for_loss(p):
    p = np.asarray(p)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected finite probabilities in [0, 1]")
    # 1 - 1e-12 rounds to 1 in float32. Widen saturated estimates while
    # retaining the original precision of the frozen study's interior scores.
    if ((p == 0) | (p == 1)).any():
        p = p.astype(float)
    return np.clip(p, 1e-12, 1 - 1e-12)


def metrics(y, p):
    if isinstance(y, pd.Series) and isinstance(p, pd.Series) and not y.index.equals(p.index):
        raise ValueError("Misaligned probabilities and outcomes")
    y, p = np.asarray(y), clip_for_loss(p)
    if y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary outcome per probability")
    if not len(y):
        # A partial test season can contain only pushes.
        return dict(games=0, accuracy=None, log_loss=None, brier=None)
    return dict(games=len(y), accuracy=float(np.mean((p >= .5) == y)),
                log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
                brier=float(np.mean((p - y) ** 2)))


def signal(probability, home, away):
    candidates = [(edge(probability, home), "home"), (edge(1 - probability, away), "away")]
    ev, side = max(candidates)
    return side if ev >= MIN_EDGE else "pass"


def profit(side, home_win, home, away):
    if side == "pass":
        return 0.
    if side not in ("home", "away"):
        raise ValueError("Unknown side")
    if (side == "home") != bool(home_win):
        return -1.
    return net_odds(home if home_win else away)


def simulate(rows, probs):
    sides = [signal(p, h, a) for p, h, a in zip(probs, rows.ML_Home, rows.ML_Away, strict=True)]
    results = [profit(s, y, h, a) for s, y, h, a in
               zip(sides, rows["Home-Team-Win"], rows.ML_Home, rows.ML_Away, strict=True)]
    bankroll = np.cumsum([0., *results])
    count = len(sides) - sides.count("pass")
    # Cluster by game date. Resample active slates to retain within-day dependence.
    active = pd.DataFrame({"day": rows.Date, "units": results, "bets": np.array(sides) != "pass"})
    days = active[active.bets].groupby("day")[["units", "bets"]].sum().to_numpy(dtype=float)
    interval = None
    if len(days) >= 10:
        samples = np.random.default_rng(42).integers(len(days), size=(5000, len(days)))
        units, stakes = days[samples].sum(axis=1).T
        interval = np.quantile(units / stakes, [.025, .975]).tolist()
    return dict(bets=count, units=sum(results), roi=sum(results) / count if count else None,
                day_bootstrap_roi_95=interval,
                max_drawdown=float((np.maximum.accumulate(bankroll) - bankroll).max())), sides, results


def split(frame, year):
    start = f"{year}-10-01"
    return frame.Date < start, frame.Date.between(start, f"{year + 1}-09-30")


def choose(rows, x, y, names):
    scores = {}
    for name in names:
        for penalty in (20, 500, 5000):
            predictions, actual = [], []
            for year in VALIDATION:
                train, val = split(rows, year)
                if not val.any():
                    raise ValueError(f"Missing validation season {year}")
                model = fit(x[train], y[train], name, penalty)
                predictions.extend(predict(x[val], model))
                actual.extend(y[val])
            scores[f"{name}/{penalty}"] = metrics(actual, predictions)["log_loss"]
    name, penalty = min(scores, key=scores.get).split("/")
    return (name, int(penalty)), scores


def input_hash(rows, x, version):
    """Hash model inputs and targets independently of SQLite page layout."""
    source = pd.concat([rows[KEY + ["SnapshotDate", "Score", "Win_Margin", "ML_Home", "ML_Away"]], x], axis=1)
    if version == 2:
        # Mixed archived price strings and their exported numeric equivalents must agree.
        source = source.astype({"ML_Home": float, "ML_Away": float})
    return hashlib.sha256(source.to_csv(index=False, float_format="%.10g").encode()).hexdigest()


def train(rows, skipped, through, *, injuries=False, version=1):
    if version not in (1, 2) or (version == 2) != ("FinalID" in rows):
        raise ValueError("Forecast version and evidence disagree")
    if version == 2 and (rows.FinalID.isna().any() or not rows.snapshot_status.eq("verified").all()):
        raise ValueError("Missing verified v2 training evidence")
    if injuries:
        from .injuries import inputs
        x = inputs(rows, rows)
    else:
        x = build(rows)
    y = rows["Home-Team-Win"].astype(int)
    over = (rows.Score > rows.OU).astype(int)
    settled = rows.Score != rows.OU
    if injuries:
        # Same fixed penalty as the matched report experiment. The injury
        # archive starts after the default model's first validation season.
        ml, total = ("injury_moneyline", 500), ("injury_total", 500)
        ml_scores, total_scores = {}, {}
    else:
        ml, ml_scores = choose(rows, x, y, ["calibration", "moneyline"])
        total, total_scores = choose(rows[settled], x[settled], over[settled], ["total", "intercept"])
    report = dict(validation_log_loss=dict(moneyline=ml_scores, totals=total_scores),
                  validation_seasons=[] if injuries else list(VALIDATION), excluded_bad_price=skipped,
                  minimum_ev=MIN_EDGE, stake_units=1, tests={})
    output = []
    for year in range(FIRST_TEST, int(rows.Date.max()[:4]) + 1):
        past, test = split(rows, year)
        if not test.any():
            continue
        fold = rows[test]
        probs = predict(x[test], fit(x[past], y[past], *ml))
        team = predict(x[test], fit(x[past], y[past], "team", 20))
        tp = predict(x[test], fit(x[past & settled], over[past & settled], *total))
        nonpush = settled[test].to_numpy()
        simulation, sides, returns = simulate(fold, probs)
        reliability = []
        for lower in np.arange(10) / 10:
            bucket = (probs >= lower) & (probs < (round(lower * 10) + 1) / 10)
            if bucket.any():
                reliability.append(dict(games=int(bucket.sum()), predicted=float(probs[bucket].mean()),
                                        observed=float(y[test].to_numpy()[bucket].mean())))
        report["tests"][str(year)] = dict(reliability=reliability,
            start=fold.Date.min(), end=fold.Date.max(), train_end=rows[past].Date.max(),
            team=metrics(y[test], team), market=metrics(y[test], fold.fair),
            moneyline=metrics(y[test], probs), paper=simulation,
            team_paper=simulate(fold, team)[0], market_paper=simulate(fold, fold.fair)[0],
            totals=metrics(over[test & settled], tp[nonpush]), pushes=int((~nonpush).sum()),
            totals_coin=metrics(over[test & settled], np.full(nonpush.sum(), .5)))
        details = fold[KEY + ["SnapshotDate", "ML_Home", "ML_Away", "Sportsbook", "fair",
                              "Home-Team-Win", "OU", "Score", "OverOdds", "UnderOdds"]].copy()
        output.append(details.assign(home_probability=probs, team_probability=team,
                                     over_if_no_push=tp, side=sides, units=returns))
    if not output:
        raise ValueError("Missing test games")
    # Deployment may be earlier than the last evaluation game. Never fit
    # today's remaining slate on scores that were finalized earlier today.
    eligible = rows.Date <= through.isoformat()
    if not eligible.any() or through < date(2025, 9, 30):
        raise ValueError("Cutoff must follow the validation seasons")
    rows, x, y = rows[eligible], x[eligible], y[eligible]
    over, settled = over[eligible], settled[eligible]
    bundle = dict(version=version, through=rows.Date.max(), data_sha256=input_hash(rows, x, version),
                  moneyline=fit(x, y, *ml), totals=fit(x[settled], over[settled], *total))
    report.update(through=bundle["through"], data_sha256=bundle["data_sha256"], moneyline=ml, totals=total)
    return bundle, report, pd.concat(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--injuries", action="store_true", help="Fit the experimental NBA report bundle")
    parser.add_argument("--compare", action="store_true",
                        help="Also compare and fit player-aware XGBoost and neural models with --injuries")
    parser.add_argument("--through", type=date.fromisoformat,
                        default=datetime.now(EASTERN).date() - timedelta(days=1),
                        help="Last game day for the deployable fit, default yesterday Eastern")
    args = parser.parse_args()
    if args.compare and not args.injuries:
        parser.error("--compare requires --injuries")
    if args.out is None:
        args.out = INJURY_BUNDLE.parent if args.injuries else ROOT / "Data/Backtests/forecast"
    rows, skipped = historical()
    count = len(rows)
    if args.injuries:
        from .injuries import attach
        rows = attach(rows)
    bundle, report, predictions = train(rows, skipped, args.through, injuries=args.injuries)
    if args.injuries:
        report.update(excluded_missing_coverage=count - len(rows), report_mode="historical publication time")
    args.out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    for name, data in [(BUNDLE.name, bundle), ("evaluation.json", report)]:
        (args.out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    if args.compare:
        from .player_models import compare
        compare(rows, args.through, args.out / "players")


if __name__ == "__main__":
    main()
