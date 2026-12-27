"""Run a private, offline model comparison against a completed Phase 2 export."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from multiprocessing import get_context
import re

import numpy as np
import pandas as pd

from . import ROOT, baseline, features, model, neural, train, trees, tuning


ESTIMATORS = {"neural": neural.predict_variant, "extra": trees.predict_variant,
              "xgb": trees.predict_variant, "ridge": tuning.ridge}
TASKS = {"moneyline": features.MONEY, "total": features.TOTAL}
TEST = (2025, 2026)


def configurations(family):
    """One hundred distinct parameter settings per family. Seeds stay fixed."""
    if family == "ridge":
        return [dict(penalty=float(p)) for p in np.geomspace(1., 1e5, 100)]
    if family == "xgb":
        return [dict(trees.CONFIGS["xgb-3"], max_depth=d, min_child_weight=child,
                     reg_lambda=penalty, eta=rate, num_boost_round=rounds)
                for d, (child, penalty), (rate, rounds) in product(
                    range(1, 6), [(25, 25), (40, 100), (80, 50), (140, 200), (200, 400)],
                    [(.01, 30), (.02, 50), (.04, 40), (.05, 80)])]
    if family == "extra":
        return [dict(trees.CONFIGS["extra-1"], max_depth=d, min_samples_leaf=leaf,
                     max_features=fraction, shrink=shrink)
                for d, leaf, (fraction, shrink) in product(
                    range(2, 7), [25, 50, 100, 150, 200], [(.3, .2), (.5, .4), (.7, .6), (1., .8)])]
    if family == "neural":
        return [dict(neural.CONFIGS["n8"], widths=widths, l2=l2, dropout=dropout, rate=rate, epochs=epochs)
                for widths, (l2, dropout), (rate, epochs) in product(
                    [[8], [16], [16, 8], [24, 8], [32, 12]],
                    [(.002, .25), (.005, .15), (.01, .3), (.02, 0.), (.08, 0.)],
                    [(.001, 6), (.002, 12), (.003, 16), (.005, 8)])]
    raise ValueError("Unknown model family")


def _folder(root, parent, name):
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("Expected a single run name")
    return baseline.checked_path(root, parent + "/" + name)


def load_source(root, source):
    directory = _folder(root, "Data/Backtests/phase-2", source)
    report = baseline.read(directory / "report.json")
    if report["version"] != 2 or report["quality"]["status"] != "passed":
        raise ValueError("Expected a verified Phase 2 export")
    hashes = {}

    def read(name):
        contents = (directory / name).read_bytes()
        hashes[name] = sha256(contents).hexdigest()
        if hashes[name] != report["files"][name]:
            raise ValueError(f"Invalid checksum for {name}")
        return pd.read_csv(BytesIO(contents), compression="gzip" if name.endswith(".gz") else None,
                           float_precision="round_trip", low_memory=False)

    rows = read("pregame-v2.csv.gz")
    matched = read("matched.csv")
    if (len(rows) != report["quality"]["candidate_games"] or not rows.Date.is_monotonic_increasing
            or rows.duplicated(train.KEY).any() or not rows.snapshot_status.eq("verified").all()
            or rows.FinalID.isna().any() or rows.FinalID.duplicated().any()
            or not rows.SnapshotDate.lt(rows.Date).all()
            or not rows["Home-Team-Win"].eq(rows.Win_Margin.gt(0)).all()
            or not rows.Score.eq(rows.HomePoints + rows.AwayPoints).all()):
        raise ValueError("Inconsistent verified game history")
    x = features.build(rows)
    fitted = rows.Date <= report["training_cutoff"]
    if train.input_hash(rows[fitted], x[fitted], 2) != report["comparison"]["fits"]["corrected"]["features_sha256"]:
        raise ValueError("Phase 2 feature fingerprint mismatch")
    return rows, x, matched, hashes


def _write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _predictions(rows, matrix, targets, years, params, estimator):
    return pd.concat([tuning.predict_fold(rows, matrix, *targets, year, params, estimator)
                      for year in years])


def _select(rows, matrix, targets, family, directory):
    y, _, _ = targets
    trials = []
    with (directory / "trials.jsonl").open("x") as stream:
        for number, params in enumerate(configurations(family), 1):
            p = _predictions(rows, matrix, targets, train.VALIDATION, params, ESTIMATORS[family])
            scores = train.metrics(y.loc[p.index], p)
            trial = dict(trial=number, params=params, **scores)
            trials.append(trial)
            print(json.dumps(trial, allow_nan=False), file=stream, flush=True)
            if number % 20 == 0:
                print(directory.parent.name, family, number, "trials", flush=True)
    return min(trials, key=lambda t: t["log_loss"])


def _evaluate(rows, labels, p, task, matched, directory):
    held = rows.loc[p.index]
    forecasts = pd.DataFrame({"candidate": p})
    if task == "moneyline":
        forecasts["no_vig"] = held.fair
    else:
        forecasts["coin"] = .5
    if matched is not None:
        # Use only previously saved out-of-fold predictions keyed to these exact games.
        ref = held[train.KEY].join(matched.set_index(train.KEY), on=train.KEY, validate="one_to_one")
        for field in ["Score", "Home-Team-Win", "OU", "fair"]:
            if not held[field].eq(ref[field]).all():
                raise ValueError("Inconsistent reference games")
        forecasts["original_v1"] = ref["original" if task == "moneyline" else "original_over"]
    actual = labels.loc[held.index]
    held[train.KEY].assign(actual=actual).join(forecasts).to_csv(directory / "predictions.csv", index=False)
    scores = {}
    for year in (*TEST, "pooled"):
        sample = forecasts if year == "pooled" else forecasts[train.split(held, year)[1]]
        scores[str(year)] = {key: train.metrics(actual.loc[sample.index], col) for key, col in sample.items()}
    return scores


def _refit(family, params, matrix, targets, directory):
    labels, offsets, eligible = targets
    x = matrix[eligible].to_numpy(float)
    y = labels[eligible].to_numpy(float)
    base = offsets[eligible].to_numpy(float)
    # Check the export on a small batch. This is a reload check only.
    sample, offset = x[-32:], base[-32:]
    expected = ESTIMATORS[family](x, y, sample, base, offset, params, save=directory)
    if family == "ridge":
        loaded = model.predict_ridge(sample, offset, baseline.read(directory / "model.json"))
    else:
        engine = neural if family == "neural" else trees
        loaded = engine.predict_saved(sample, offset, directory)
    np.testing.assert_allclose(loaded, expected, rtol=1e-6, atol=1e-7)
    return {path.name: baseline.digest(path) for path in sorted(directory.iterdir())}


def run_family(rows, x, task, family, columns, out, matched=None):
    """Select within one family, score chronologically, then refit on all eligible games."""
    if family not in ESTIMATORS or task not in TASKS:
        raise ValueError("Unknown market or family")
    matrix = x[columns]
    if (not matrix.index.equals(rows.index) or not rows.index.is_unique
            or matrix.columns.has_duplicates or not np.isfinite(matrix.to_numpy()).all()):
        raise ValueError("Invalid or misaligned inputs")
    targets = tuning.inputs(rows, x, task)
    y, _, eligible = targets
    directory = out / task / family
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    winner = _select(rows, matrix, targets, family, directory)
    params = winner["params"]
    p = _predictions(rows, matrix, targets, TEST, params, ESTIMATORS[family])
    scores = _evaluate(rows, y, p, task, matched, directory)
    files = _refit(family, params, matrix, targets, directory)
    dates = rows.Date[eligible]
    result = dict(task=task, family=family, columns=list(columns), feature_version=2,
                  offset="market logit" if task == "moneyline" else "zero",
                  validation=winner, evaluation=scores, training_games=len(dates),
                  start=dates.min(), through=dates.max(), files=files, reload_verified=True)
    _write(directory / "result.json", result)
    return result


def _with_reports(root, rows):
    from . import injuries

    covered = injuries.attach(rows, root / "Data/player_observations.sqlite")
    evidence = covered[train.KEY + ["cutoff", "tip"] + injuries.COLUMNS]
    digest = sha256(evidence.to_csv(index=False, float_format="%.17g").encode()).hexdigest()
    columns = {"moneyline": features.MONEY + features.REPORT,
               "total": features.TOTAL + features.REPORT_TOTAL}
    return covered, injuries.inputs(covered, covered), columns, digest


def run(root, source, name, workers=4, *, with_reports=False):
    out = _folder(root, "Models/candidates", name)
    rows, x, matched, hashes = load_source(root, source)
    schema, report_hash = TASKS, None
    if with_reports:
        rows, x, schema, report_hash = _with_reports(root, rows)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(source=source, files=hashes, runtime=baseline.runtime(root), promotion="blocked",
                  injury_features_sha256=report_hash,
                  real_money="PASS", selection="minimum pooled validation log loss",
                  trials_per_family=100, validation_seasons=train.VALIDATION, test_seasons=TEST,
                  games=len(rows), pushes=int(rows.Score.eq(rows.OU).sum()), results=[])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(run_family, rows, x, task, family, columns, out, matched)
                for family in ESTIMATORS for task, columns in schema.items()]
        report["results"] = [job.result() for job in jobs]
    _write(out / "report.json", report)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Completed run name under Data/Backtests/phase-2")
    parser.add_argument("name", help="New run name under Models/candidates")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--injuries", action="store_true", help="Use only games covered by pregame NBA injury reports")
    args = parser.parse_args()
    directory = run(ROOT, args.source, args.name, args.workers, with_reports=args.injuries)
    print(directory / "report.json")


if __name__ == "__main__":
    main()
