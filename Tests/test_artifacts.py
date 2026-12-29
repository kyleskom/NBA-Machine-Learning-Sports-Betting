"""Ordered schemas, selection and model compatibility on a frozen offline sample."""

import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import check_feature_alignment as checker
from src.paths import DATA_DIR, MODEL_DIR, ROOT
from src.Predict import NN_Runner, XGBoost_Runner
from src.Predict.artifacts import revision, select_model, validate_schema
from src.Predict.calibration import load_calibration
from src.Utils.features import REST, TEAM, canonical_columns, check_order, feature_names


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def file(self, name, day):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        os.utime(path, (day, day))
        return path

    def test_keras_ranks_accuracy_before_time_and_skips_metadata(self):
        first = self.file("NN_Models/Trained-Model-ML-70.3.h5", 1)
        self.file("Trained-Model-ML-70.1.keras", 2)
        self.file("Trained-Model-ML-999.keras", 3)
        self.file("Trained-Model-ML-95.features.txt", 4)
        latest = self.file("Trained-Model-ML-invalid.keras", 5)
        self.assertEqual(select_model("nn", False, self.root), first)
        self.assertEqual(select_model("nn", False, self.root, latest=True), latest)
        directory = self.root / "Trained-Model-ML-70.3_saved"
        directory.mkdir()
        self.assertEqual(select_model("nn", False, self.root), directory)
        with self.assertRaises(FileNotFoundError):
            select_model("nn", True, self.root)

    def test_xgb_ranks_time_first_and_refreshes_replaced_files(self):
        self.file("XGBoost_Models/XGBoost_89%_UO.json", 1)
        self.file("XGBoost_Models/XGBoost_65%_UO.json", 2)
        chosen = self.file("XGBoost_Models/XGBoost_66%_UO.json", 2)
        self.assertEqual(select_model("xgb", True, self.root), chosen)
        companion = chosen.with_name(chosen.stem + "_calibration.pkl")
        before = revision(chosen, companion)
        self.assertIsNone(load_calibration(chosen, companion))
        companion.write_bytes(b"invalid")
        self.assertNotEqual(before, revision(chosen, companion))
        with self.assertLogs("src.Predict.calibration", level="WARNING") as log:
            self.assertIsNone(load_calibration(chosen, companion))
        self.assertIn("Using raw probabilities", str(log.output))
        with self.assertRaises(FileNotFoundError):
            select_model("xgb", False, self.root)

    def test_alignment_rejects_equal_width_permutations_and_duplicate_names(self):
        names = feature_names("xgb", True)
        model = self.root / "fake.json"
        with self.assertRaisesRegex(ValueError, "expected 107"):
            validate_schema(model, "xgb", True, 106)
        for bad in [names[1:] + names[:1], [names[0]] + names[:-1], feature_names("nn", True)]:
            model.with_suffix(".features.txt").write_text("\n".join(bad))
            with self.assertRaisesRegex(ValueError, "Feature"):
                validate_schema(model, "xgb", True, len(names))
        original = TEAM + TEAM + REST
        check_order(canonical_columns(original), feature_names("nn", False))
        with self.assertRaises(ValueError):
            check_order(canonical_columns(original[:-1]), feature_names("xgb", False))

    def test_named_boosters_validate_order_and_reload_after_replacement(self):
        import xgboost as xgb

        names = feature_names("xgb", False)
        frame = pd.DataFrame(np.zeros((4, len(names))), columns=names)
        data = xgb.DMatrix(frame.to_numpy(), feature_names=names, label=[0, 1, 1, 1])
        booster = xgb.train({"objective": "multi:softprob", "num_class": 2, "nthread": 1},
                            data, num_boost_round=1)
        path = self.root / "named.json"
        booster.save_model(path)
        with patch.object(XGBoost_Runner, "select_model", return_value=path):
            result = XGBoost_Runner.probabilities(frame, False)
            self.assertEqual(result.shape, (4, 2))
            booster.feature_names = names[::-1]
            booster.save_model(path)
            with self.assertRaisesRegex(ValueError, "Feature 0"):
                XGBoost_Runner.probabilities(frame, False)
            with self.assertRaisesRegex(ValueError, "Feature 0"):
                validate_schema(path, "xgb", False, *checker.model_inputs(path, "xgb"))

    def test_csv_latest_and_explicit_model_selection(self):
        csv = self.root / "frame.csv"
        csv.write_text(",".join(TEAM + TEAM + REST + ["OU"]))
        self.assertEqual(checker.load_frame_columns(csv), feature_names("nn", True))
        with redirect_stdout(io.StringIO()) as output:
            checker.main(["--frame-uo", str(csv), "--latest",
                          "--nn-ml-model", str(select_model("nn", False))])
        self.assertIn("Runner selection", output.getvalue())
        self.assertEqual(output.getvalue().count("ordered inputs"), 4)

    def test_xgb_only_does_not_import_tensorflow(self):
        subprocess.run([sys.executable, "-c",
                        "import sys, main; assert 'tensorflow' not in sys.modules"],
                       cwd=ROOT, check=True)


class FrozenModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with closing(sqlite3.connect((DATA_DIR / "dataset.sqlite").as_uri() + "?mode=ro", uri=True)) as con:
            cls.rows = pd.read_sql_query('SELECT * FROM "dataset_2012-26" ORDER BY rowid LIMIT 2', con)

    def test_shipped_sigmoid_matches_trusted_legacy_predictions(self):
        # Reference values from a separate process loading the original calibrators.
        references = {
            False: [[.31646103, .68353897], [.65811008, .34188992]],
            True: [[.49678596, .49467433, .00853970], [.47899946, .51237286, .00862768]],
        }
        for totals, expected in references.items():
            kind = "50.1%_UO" if totals else "68.9%_ML"
            model = next((MODEL_DIR / "XGBoost_Models").glob(f"XGBoost_{kind}_*.json"))
            frame = self.rows[feature_names("nn", totals)]
            with patch.object(XGBoost_Runner, "select_model", return_value=model):
                actual = XGBoost_Runner.probabilities(frame, totals)
                raw = XGBoost_Runner.probabilities(frame, totals, raw=True)
            np.testing.assert_allclose(actual, expected, atol=2e-6)
            self.assertFalse(np.allclose(raw, actual))

    def test_keras_loads_both_tasks_and_normalizes_the_correct_columns(self):
        for totals in (False, True):
            frame = self.rows[feature_names("nn", totals)]
            kind = "OU" if totals else "ML"
            path = next((MODEL_DIR / "NN_Models").glob(f"Trained-Model-{kind}-*.keras"))
            with patch.object(NN_Runner, "select_model", return_value=path):
                scores = NN_Runner.probabilities(frame, totals)
            self.assertEqual(scores.shape, (len(frame), 3 if totals else 2))
            np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
