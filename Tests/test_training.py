"""Offline training contracts. All writes go to a disposable directory."""

import importlib
import io
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.paths import ROOT
from src.training import common, logistic, nn, xgb
from src.training.common import MONEYLINE, TOTALS
from src.Utils.features import MATCHUP, feature_names


def games(n=120, *, pregame=False):
    i = np.arange(n)
    days = pd.Timestamp("2025-01-01") + pd.to_timedelta(i // 2, unit="D")
    data = pd.DataFrame({
        "Date": days, "Date.1": days, "index": i, "index.1": i,
        "TEAM_NAME": "Boston", "TEAM_NAME.1": "Miami",
        "GP": 1 + i % 2, "GP.1": 3 + i % 3,
        "Score": 221 + i % 3, "Home-Team-Win": i % 2,
        "OU": 222.5, "OU-Cover": i % 3,
        "Days-Rest-Home": 1, "Days-Rest-Away": 3,
    })
    if pregame:
        other = [name for name in MATCHUP if name not in data]
        data = pd.concat([data, pd.DataFrame(0.0, index=data.index, columns=other)], axis=1)
        data = data[[*MATCHUP, "OU", "Days-Rest-Home", "Days-Rest-Away",
                     "Home-Team-Win", "OU-Cover", "Date"]]
        data["SnapshotDate"] = days - pd.Timedelta(days=1)
    return data


def write_table(path, table, frame):
    with closing(sqlite3.connect(path)) as db:
        frame.to_sql(table, db, index=False)


class TrainingContractTests(unittest.TestCase):
    def test_six_original_modules_keep_feature_values_and_order(self):
        frame = games(6).iloc[[4, 2, 0]]
        for family, prefix in (("xgb", "XGBoost_Model"), ("nn", "NN_Model"),
                               ("logistic", "Logistic_Regression")):
            for suffix, target in (("ML", MONEYLINE), ("UO", TOTALS)):
                with self.subTest(family=family, suffix=suffix):
                    module = importlib.import_module(f"src.Train-Models.{prefix}_{suffix}")
                    X, y = module.prepare_data(frame)
                    columns = ["GP", "GP.1", "Days-Rest-Home", "Days-Rest-Away"]
                    if target.totals:
                        columns.insert(4 if family == "nn" else 2, "OU")
                    ordered = frame.sort_values("Date")
                    expected = ordered[columns].to_numpy(dtype=float)
                    if family == "nn":
                        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                    np.testing.assert_array_equal(X, expected)
                    np.testing.assert_array_equal(y, ordered[target.column])

    def test_versioned_table_requires_a_prior_calendar_day(self):
        frame = games(6, pregame=True)
        for family in ("logistic", "nn", "xgb"):
            for target in (MONEYLINE, TOTALS):
                features, _, dates = common.prepare_frame(frame, target, family)
                self.assertEqual(list(features), feature_names(family, target.totals))
                self.assertEqual(features.shape[1], 107 if target.totals else 106)
                self.assertEqual(len(dates), 6)
        for value in [frame.at[0, "Date"], pd.Timestamp("2026-01-01"), pd.NaT]:
            with self.subTest(snapshot=value):
                frame.at[0, "SnapshotDate"] = value
                with self.assertRaisesRegex(ValueError, "strictly earlier"):
                    common.prepare_frame(frame, TOTALS, "xgb")
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "games.sqlite"
            write_table(db, common.PREGAME_TABLE, games(6))
            with self.assertRaisesRegex(ValueError, "requires SnapshotDate"):
                common.load_dataset(common.PREGAME_TABLE, db)

    def test_splits_use_legacy_indices_or_whole_pregame_days(self):
        values = np.arange(30)
        a, b, c, *_ = nn.split_time_series(values, values)
        np.testing.assert_array_equal(a, values[:24])
        np.testing.assert_array_equal(b, values[24:27])
        np.testing.assert_array_equal(c, values[27:])
        days = values // 2
        a, b, c, *_ = nn.split_time_series(values, values, dates=days)
        self.assertLess(days[a[-1]], days[b[0]])
        self.assertLess(days[b[-1]], days[c[0]])
        for train, valid in common.folds(len(days), 3, days):
            self.assertLess(days[train[-1]], days[valid[0]])
        with self.assertRaisesRegex(ValueError, "distinct game days"):
            nn.split_time_series(values, values, dates=np.zeros(30))

    def test_logistic_estimators_keep_solver_choices_and_fold_local_imputation(self):
        for target, solver, iterations in [(MONEYLINE, "liblinear", 3000), (TOTALS, "saga", 4000)]:
            for penalty in ("l1", "l2"):
                model = logistic.build_model(target, 1.0, penalty)
                self.assertEqual(model[-1].solver, solver if penalty == "l1" else "lbfgs")
                self.assertEqual(model[-1].max_iter, iterations)
                self.assertEqual(model[-1].multi_class, "multinomial" if target.totals else "auto")
                self.assertEqual(model[-1].class_weight, "balanced")
        frame = pd.DataFrame({"val": [1, 3, np.nan, 9999], "empty": [np.nan] * 4})
        model.fit(frame.iloc[:3], [0, 1, 2])
        np.testing.assert_array_equal(model[0].statistics_, [2, 0])

    def test_logistic_missing_default_falls_back_and_prints_report(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "games.sqlite"
            write_table(db, logistic.FALLBACK_DATASET, games())
            with self.assertRaisesRegex(ValueError, "Available tables: dataset_2012-26"):
                common.load_dataset("missing", db)
            with redirect_stdout(io.StringIO()) as out:
                logistic.main(MONEYLINE, ["--trials", "1", "--splits", "2", "--database", str(db)])
            self.assertEqual(list(Path(tmp).iterdir()), [db])
        for field in ("Using dataset_2012-26", "Best val log loss:", "Test accuracy:",
                      "Test log loss:", "Classification report:", "precision", "recall"):
            self.assertIn(field, out.getvalue())

    def test_nn_training_medians_exclude_validation_and_test_values(self):
        frame = games(10)
        frame["GP"] = [1, 3, np.inf, np.nan, 1, 3, 1, 3, 9999, np.nan]
        *_, medians = nn.prepare_splits(frame, TOTALS, 0.1, 0.1)
        self.assertEqual(medians["GP"], 2.0)
        self.assertEqual(medians.index[-1], "OU")

    def test_nn_seed_filename_and_output_shape(self):
        params = nn.sample_params(np.random.default_rng(42))
        self.assertEqual(params["units"], [192, 96])
        self.assertEqual(params["epochs"], 82)
        self.assertEqual(nn.model_name(TOTALS, 0.507, params),
                         "Trained-Model-OU-50.7_d2_u192_dr0p176_bn0_l20p000_lr0p000_bs256.keras")
        for target in (MONEYLINE, TOTALS):
            model = nn.build_model(6, params, target=target)
            self.assertEqual(model.output_shape, (None, target.classes))

    def test_single_epoch_nn_writes_medians_schema_and_removes_temporary_model(self):
        params = dict(nn.sample_params(np.random.default_rng(42)), epochs=1, units=[4])
        with TemporaryDirectory() as tmp, patch.object(nn, "sample_params", return_value=params):
            db = Path(tmp) / "data.sqlite"
            write_table(db, nn.DEFAULT_DATASET, games())
            with redirect_stdout(io.StringIO()):
                path = nn.main(MONEYLINE, ["--trials", "1", "--database", str(db), "--model-dir", tmp])
            self.assertTrue(path.exists())
            self.assertFalse(list(Path(tmp).rglob("best*temp*")))
            self.assertEqual(path.with_suffix(".features.txt").read_text().splitlines(),
                             ["GP", "GP.1", "Days-Rest-Home", "Days-Rest-Away"])
            np.testing.assert_array_equal(np.loadtxt(path.with_suffix(".medians.txt")), [1.5, 4, 1, 3])

    def test_repeated_fit_keeps_previous_model_and_its_sidecars(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trained.json"
            self.assertEqual(common.available_path(path), path)
            path.write_text("original")
            self.assertEqual(common.available_path(path).name, "trained_run2.json")
            (path.parent / "trained_run2_calibration.pkl").touch()
            self.assertEqual(common.available_path(path).name, "trained_run3.json")
            self.assertEqual(path.read_text(), "original")

    def test_xgb_seed_rounds_and_per_fold_weights(self):
        for target in (MONEYLINE, TOTALS):
            params, rounds = xgb.sample_params(np.random.default_rng(42), 43, target=target)
            self.assertEqual(rounds, 1401)
            self.assertEqual(params["num_class"], target.classes)
            self.assertEqual(params["seed"], 43)
            self.assertEqual(params["max_depth"], 9)
            self.assertAlmostEqual(params["eta"], 0.1059335074)
        folds = common.folds(9, 2)
        y = np.array([0, 0, 1, 2, 2, 2, 1, 1, 1])
        for train, _ in folds:
            weights = xgb.compute_sample_weights(y[train], 3)
            for label in np.unique(y[train]):
                self.assertAlmostEqual(weights[y[train] == label].sum(), len(train) / 3)

    def test_xgb_calibrator_round_trips_in_fresh_process_and_none_skips_it(self):
        frame = games(pregame=True)
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "data.sqlite"
            write_table(db, common.PREGAME_TABLE, frame)
            for method in ("sigmoid", "none", "isotonic"):
                directory = Path(tmp) / method
                params, _ = xgb.sample_params(np.random.default_rng(42), 43, target=TOTALS)
                params.update(nthread=1, max_depth=2)
                args = ["--dataset", common.PREGAME_TABLE, "--trials", "1", "--splits", "2",
                        "--calibration", method]
                with patch.object(xgb, "sample_params", return_value=(params, 2)), redirect_stdout(io.StringIO()):
                    path = xgb.main(TOTALS, [*args, "--database", str(db), "--model-dir", str(directory)])
                self.assertIn("%_UO_", path.name)
                self.assertTrue(path.name.endswith("_nb2_pregame_v1.json"))
                self.assertEqual(path.with_suffix(".features.txt").read_text().splitlines(),
                                 feature_names("xgb", True))
                sidecar = directory / f"{path.stem}_calibration.pkl"
                self.assertEqual(sidecar.exists(), method != "none")
                if method == "sigmoid":
                    result = subprocess.run(
                        [sys.executable, "-c", """
import joblib, numpy as np, sys
model = joblib.load(sys.argv[1])
np.testing.assert_array_equal(model.classes_, [0, 1, 2])
probs = model.predict_proba(np.ones((2, 107)))
np.testing.assert_allclose(probs.sum(axis=1), [1, 1])
print(probs.shape)
""", str(sidecar)], cwd=ROOT, check=True, capture_output=True, text=True,
                    )
                    self.assertIn("(2, 3)", result.stdout)
