"""Offline fixtures for the private Phase 2 candidate sweep."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast import baseline, features, injuries, refresh, train


def sample():
    rows = pd.DataFrame([
        dict(Date=f"{year}-11-0{i}", SnapshotDate=f"{year}-10-31", Home="A", Away="B",
             ML_Home=-110, ML_Away=-110, fair=.5, Score=score, OU=210, Win_Margin=home * 2 - score,
             HomePoints=home, AwayPoints=score - home, FinalID=f"{year}-{i}", snapshot_status="verified")
        for year in range(2021, 2027) for i, (score, home) in enumerate([(209, 105), (210, 104), (211, 105)], 1)])
    rows["Home-Team-Win"] = rows.Win_Margin.gt(0).astype(int)
    x = pd.DataFrame(dict(market=0., rest=np.arange(len(rows)) % 4))
    matched = rows.loc[rows.Date >= "2025-10-01", train.KEY + ["fair", "Score", "Home-Team-Win", "OU"]]
    return rows, x, matched.assign(original=.52, original_over=.48)


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_injury_features_have_separate_schema_and_fingerprint(self):
        rows, x, _ = sample()
        covered = rows.iloc[:6].assign(cutoff="a", tip="b", **dict.fromkeys(injuries.COLUMNS, 0.))
        with patch.object(injuries, "attach", return_value=covered) as attach, \
                patch.object(injuries, "build", return_value=x.iloc[:6]):
            filtered, inputs, columns, digest = refresh._with_reports(self.root, rows)
            attach.assert_called_once_with(rows, self.root / "Data/player_observations.sqlite")
            self.assertEqual(len(filtered), 6)
            self.assertTrue(inputs.index.equals(filtered.index))
            self.assertEqual(columns["moneyline"], features.MONEY + features.REPORT)
            self.assertEqual(columns["total"], features.TOTAL + features.REPORT_TOTAL)
            covered.loc[0, features.REPORT[0]] = 1.
            self.assertNotEqual(refresh._with_reports(self.root, rows)[-1], digest)

    def test_trials_differ_by_settings_beyond_seeds(self):
        for family in refresh.ESTIMATORS:
            params = refresh.configurations(family)
            self.assertEqual(params, refresh.configurations(family))
            distinct = {json.dumps({k: v for k, v in p.items() if k not in {"seed", "random_state"}},
                                   sort_keys=True) for p in params}
            self.assertEqual(len(params), 100)
            self.assertEqual(len(distinct), 100)

    def test_partial_or_modified_source_is_rejected(self):
        rows, x, matched = sample()
        directory = self.root / "Data/Backtests/phase-2/fixture"
        directory.mkdir(parents=True)
        rows.to_csv(directory / "pregame-v2.csv.gz", index=False)
        matched.to_csv(directory / "matched.csv", index=False)
        fitted = rows.Date < "2025"
        digest = train.input_hash(rows[fitted], x[fitted], 2)
        report = dict(version=2, quality=dict(status="passed", candidate_games=len(rows)),
                      training_cutoff="2024-12-31", comparison=dict(fits=dict(corrected=dict(features_sha256=digest))),
                      files={f.name: baseline.digest(f) for f in directory.iterdir()})
        (directory / "report.json").write_text(json.dumps(report))
        with patch.object(refresh.features, "build", return_value=x):
            loaded, _, _, _ = refresh.load_source(self.root, "fixture")
            self.assertEqual(len(loaded), len(rows))
            (directory / "matched.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                refresh.load_source(self.root, "fixture")
        with self.assertRaises(ValueError):
            refresh.load_source(self.root, "../fixture")

    def test_no_pushes_in_training_or_evaluation_and_reload(self):
        rows, x, matched = sample()
        with patch.object(refresh, "configurations", return_value=[{"penalty": 100.}]):
            result = refresh.run_family(rows, x, "total", "ridge", ["rest"], self.root, matched)
            with self.assertRaises(FileExistsError):
                refresh.run_family(rows, x, "total", "ridge", ["rest"], self.root, matched)
        self.assertTrue(result["reload_verified"])
        self.assertEqual(result["training_games"], 12)
        self.assertEqual(result["validation"]["games"], 6)
        pooled = result["evaluation"]["pooled"]
        self.assertEqual(set(pooled), {"coin", "original_v1", "candidate"})
        self.assertEqual(pooled["coin"]["games"], 4)
        self.assertAlmostEqual(pooled["coin"]["log_loss"], np.log(2))
        for name, digest in result["files"].items():
            self.assertEqual(baseline.digest(self.root / "total/ridge" / name), digest)

    def test_moneyline_benchmarks_must_match_held_out_games(self):
        rows, x, matched = sample()
        y, _, _ = refresh.tuning.inputs(rows, x, "moneyline")
        p = pd.Series(.55, index=matched.index)
        scores = refresh._evaluate(rows, y, p, "moneyline", matched.iloc[::-1], self.root)
        self.assertEqual(scores["2025"]["candidate"]["games"], 3)
        self.assertEqual(scores["2026"]["candidate"]["games"], 3)
        self.assertEqual(scores["pooled"]["no_vig"]["games"], 6)
        self.assertAlmostEqual(scores["pooled"]["no_vig"]["log_loss"], np.log(2))
        for broken in (matched.iloc[:-1], matched.assign(OU=211), matched.assign(fair=.52)):
            with self.assertRaisesRegex(ValueError, "reference games"):
                refresh._evaluate(rows, y, p, "moneyline", broken, self.root)

    def test_held_out_labels_cannot_change_selection(self):
        rows, x, _ = sample()
        x["order"] = np.arange(len(rows))
        widths = []

        def estimator(a, y, b, offset, future, params, save=None):
            self.assertLess(a[:, 0].max(), b[:, 0].min())
            self.assertLess(b[:, 0].max(), 12)  # 2025 and 2026 are never used for selection.
            widths.append(len(y))
            return np.full(len(b), params["p"])

        with patch.dict(refresh.ESTIMATORS, ridge=estimator), \
                patch.object(refresh, "configurations", return_value=[dict(p=.3), dict(p=.7)]):
            for outcome in (0, 1):
                rows.loc[rows.Date >= "2025", "Home-Team-Win"] = outcome
                targets = refresh.tuning.inputs(rows, x, "moneyline")
                folder = self.root / str(outcome)
                folder.mkdir()
                winner = refresh._select(rows, x[["order"]], targets, "ridge", folder)
                self.assertEqual(winner["params"]["p"], .3)
        self.assertEqual(widths, [3, 6, 9] * 4)
