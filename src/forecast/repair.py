"""Build and evaluate a separate, offline v2 pregame candidate from preserved inputs."""
import argparse
from datetime import date
import json
import re
import sqlite3

import pandas as pd

from . import ROOT, baseline, features, live, pregame_v2, quality_v2, train


def matched(original, corrected, skipped, through):
    """Hold game keys, prices, evaluation truth and decision rules fixed for every arm."""
    same = original.set_index(train.KEY).loc[pd.MultiIndex.from_frame(corrected[train.KEY])].reset_index()
    fixed = corrected.reset_index(drop=True)
    rates = ["ML_Home", "ML_Away", "Sportsbook", "OU", "OverOdds", "UnderOdds"]
    if not same[train.KEY + rates].equals(fixed[train.KEY + rates]):
        raise ValueError("Matched rows have different prices or identities")
    fits = {}
    forecasts = {}
    for name, frame in (("original", original), ("matched_original", same), ("corrected", fixed)):
        bundle, summary, predictions = train.train(frame, skipped, through, version=2 if name == "corrected" else 1)
        fits[name] = dict(version=bundle["version"], features_sha256=bundle["data_sha256"],
                          model_sha256=baseline.fingerprint([bundle["moneyline"], bundle["totals"]]),
                          through=bundle["through"], training_games=bundle["moneyline"]["games"],
                          moneyline=summary["moneyline"], totals=summary["totals"])
        forecasts[name] = predictions.reset_index(drop=True)
    detail = forecasts["corrected"][train.KEY + rates + ["fair", "Home-Team-Win", "Score"]].copy()
    for name, frame in forecasts.items():
        matched_rows = detail[train.KEY].merge(frame, on=train.KEY, how="left", validate="one_to_one")
        if not matched_rows[rates].equals(detail[rates]) or matched_rows.home_probability.isna().any():
            raise ValueError("Incomplete common evaluation prices or probabilities")
        detail[name] = matched_rows.home_probability
        detail[name + "_over"] = matched_rows.over_if_no_push
        _, detail[name + "_side"], detail[name + "_units"] = train.simulate(detail, detail[name])

    # Grade every arm on the same verified finals. Exclude true pushes for binary totals only.
    periods = {}
    for key in ["all", *summary["tests"]]:
        fold = detail if key == "all" else detail[train.split(detail, int(key))[1]]
        settled = fold[fold.Score.ne(fold.OU)]
        if fold.empty or settled.empty:
            raise ValueError(f"Empty matched test period {key}")
        result = dict(games=len(fold), start=fold.Date.min(), end=fold.Date.max(),
                      pushes=len(fold) - len(settled),
                      market=train.metrics(fold["Home-Team-Win"], fold.fair))
        for name in forecasts:
            result[name] = dict(moneyline=train.metrics(fold["Home-Team-Win"], fold[name]),
                                totals=train.metrics(settled.Score.gt(settled.OU), settled[name + "_over"]),
                                paper=train.simulate(fold, fold[name])[0])
        result["changed_picks"] = int(fold.original_side.ne(fold.corrected_side).sum())
        periods[key] = result
    return dict(fits=fits, periods=periods, original_test_games=len(forecasts["original"])), detail


def parity(rows, evidence):
    """Exercise the actual live board builder on historical dates, without a provider."""
    keyed = rows.set_index(train.KEY)
    lakers = keyed.loc[("2023-10-26", "Los Angeles Lakers", "Phoenix Suns")]
    thunder = keyed.loc[("2025-01-02", "Oklahoma City Thunder", "LA Clippers")]
    if (lakers["Days-Rest-Home"], lakers["Days-Rest-Away"]) != (2, 2):
        raise ValueError("Lakers and Suns must each have two days since their previous game")
    if (thunder.Score, thunder.OU, thunder["OU-Cover"]) != (214, 215, 0):
        raise ValueError("Thunder–Clippers must settle under 215")
    dates = {"2023-10-26", "2025-01-02", rows.Date.max()}
    playoffs = rows.loc[rows.Stage.eq("Playoffs"), "Date"]
    if not playoffs.empty:
        dates.add(playoffs.max())
    checks = {}
    for day, games in rows[rows.Date.isin(dates)].groupby("Date"):
        board = [dict(home=r.Home, away=r.Away, fair=r.fair, total=r.OU) for r in games.itertuples()]
        rebuilt = live.match_frame(board, date.fromisoformat(day), v2=evidence)
        columns = ["HomePrevious", "AwayPrevious", "Days-Rest-Home", "Days-Rest-Away"]
        pd.testing.assert_frame_equal(games[columns].reset_index(drop=True), rebuilt[columns], check_dtype=False)
        pd.testing.assert_frame_equal(features.build(games).reset_index(drop=True),
                                      features.build(rebuilt), check_exact=True)
        checks[day] = len(games)
    return checks


def changes(rows, candidate, audit):
    original = rows.loc[candidate.index]
    rest = ["Days-Rest-Home", "Days-Rest-Away"]
    lag = audit[["home_gp_lag", "away_gp_lag"]].gt(0)
    excluded = audit.status.replace(r"^(Home|Away) unresolved appearance.*", "unresolved prior game", regex=True)
    return dict(exclusions=excluded[excluded.ne("verified")].value_counts().to_dict(),
                rest_games=int(original[rest].ne(candidate[rest]).any(axis=1).sum()),
                rest_sides=int(original[rest].ne(candidate[rest]).to_numpy().sum()),
                regular_gp_lag_sides=int(lag.to_numpy().sum()), regular_gp_lag_games=int(lag.any(axis=1).sum()),
                stages=candidate.Stage.value_counts().to_dict(),
                changed={key: int(original[key].ne(candidate[key]).sum())
                         for key in ["Score", "Win_Margin", "OU-Cover", "Home-Team-Win"]})


def run(root, name):
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("Use a new run name with letters, digits, underscores or dashes")
    out = baseline.checked_path(root, "Data/Backtests/phase-2/" + name)
    if out.exists():
        raise FileExistsError(f"Run already exists: {out}")
    data = root / "Data"
    path = data / "player_observations.sqlite"
    if not path.is_file():
        raise ValueError("Missing local verified finals archive Data/player_observations.sqlite")
    lock = baseline.read(root / baseline.LOCK)
    baseline.check_files(root, lock["files"])
    rules = baseline.policy()
    if rules["sha256"] != lock["policy_sha256"]:
        raise ValueError("Phase 1 decision policy differs")
    with baseline.stable_database(path) as stream:
        player_digest = baseline.digest(path, stream)
        evidence = pregame_v2.Evidence.load(data)
    original, skipped = train.historical(data)
    corrected, audit = evidence.prepare(original, labels=True)
    quality = quality_v2.quality_gate(root, original, corrected, calendar=evidence.calendar)
    verified_boards = parity(corrected, evidence)
    through = date.fromisoformat(baseline.read(root / "Models/forecast.json")["through"])
    comparison, predictions = matched(original, corrected, skipped, through)
    report = dict(version=2, mode="retrospective", promotion="blocked", real_money="PASS",
                  runtime=baseline.runtime(root), policy=rules, sources=baseline.source_review(root),
                  schema={"moneyline": features.MONEY, "totals": features.TOTAL},
                  training_start=corrected.Date.min(), training_cutoff=through.isoformat(),
                  lock_sha256=baseline.digest(root / baseline.LOCK), player_sha256=player_digest,
                  verified_finals=len(evidence.calendar.games), neutral_games=len(evidence.calendar.neutral) // 2,
                  bad_prices=skipped, live_parity_games=verified_boards,
                  quality={k: v for k, v in quality.items() if k != "dispositions"},
                  changes=changes(original, corrected, audit), comparison=comparison)

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for col in ("ML_Home", "ML_Away"):
        corrected[col] = corrected[col].astype(float)
        predictions[col] = predictions[col].astype(float)
    dataset = out / "pregame-v2.csv.gz"
    corrected.to_csv(dataset, index=False, compression={"method": "gzip", "mtime": 0})
    saved = pd.read_csv(dataset, float_precision="round_trip", low_memory=False)
    fitted = saved[saved.Date <= through.isoformat()]
    if train.input_hash(fitted, features.build(fitted), 2) != comparison["fits"]["corrected"]["features_sha256"]:
        raise ValueError("Exported v2 training inputs failed to reproduce")
    audit.to_csv(out / "audit.csv", index=False)
    predictions.to_csv(out / "matched.csv", index=False)
    (out / "findings.json").write_text(json.dumps(quality["dispositions"], indent=2, allow_nan=False) + "\n")
    report["files"] = {p.name: baseline.digest(p) for p in sorted(out.iterdir())}
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="New private run name under Data/Backtests/phase-2")
    args = parser.parse_args()
    try:
        out = run(ROOT, args.name)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        parser.error(str(error))
    print(f"Verified offline v2 candidate. Real money PASS. See {out / 'report.json'}")


if __name__ == "__main__":
    main()
