"""Paired evaluation and live pricing contracts without the local NBA archive."""
from datetime import date
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast import injuries, neural, player_models as pm, trees, tuning


class PlayerModels(unittest.TestCase):
    def test_control_and_expanded_use_prior_seasons_only(self):
        x = pd.DataFrame(0., index=range(4), columns=pm.columns("moneyline")["injuries"])
        rows = pd.DataFrame({"Date": [f"{y}-11-01" for y in range(2023, 2027)],
                             "Home-Team-Win": [1, 0, 1, 1], "fair": .5})
        widths = set()

        def fit(train, labels, test, base, offsets, params, save=None):
            widths.add(train.shape[1])
            self.assertEqual(labels.tolist(), [1])
            return np.full(len(test), params)

        candidates = [("xgb", "a", .3, fit), ("xgb", "b", .7, fit)]
        with patch.object(tuning, "variants", return_value=candidates):
            for value in [0, 1]:
                rows.loc[2:, "Home-Team-Win"] = value
                result = pm._select(rows, x, "moneyline", "xgb", tuning.inputs(rows, x, "moneyline"))
                self.assertEqual(result[0], "a")
        self.assertEqual(widths, {10, 29})

    def test_no_assumed_total_payouts_and_longshot_stress(self):
        rows = pd.DataFrame(dict(Date=["2025-11-01"], Home="BOS", Away="NYK", ML_Home=-700,
                                 ML_Away=500, OU=215, Score=216, OverOdds=None, UnderOdds=None))
        rows["Home-Team-Win"] = 0
        prob = pd.Series([.65])
        stats, detail = pm._evaluate(rows, rows["Home-Team-Win"], prob, "moneyline", {})
        self.assertEqual((stats["units"], stats["capped"], stats["without_best"]), (5, 0, 0))
        self.assertEqual(detail.side.iloc[0], "away")
        stats, _ = pm._evaluate(rows, pd.Series([1]), prob, "total", {})
        self.assertEqual(stats["priced_games"], 0)
        self.assertNotIn("roi", stats)

    @unittest.skipUnless(find_spec("tensorflow") and find_spec("xgboost"), "full model runtimes")
    def test_export_and_live_batch_with_a_missing_line_and_a_missing_report(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            dest = path / "players"
            manifest = dict(through="2025-11-13", data_sha256="sample", models={})
            rng = np.random.default_rng(7)
            vectors, expected = {}, {}
            for task in ("moneyline", "total"):
                names = pm.columns(task)["injuries"]
                x = pd.DataFrame(rng.normal(size=(32, len(names))), columns=names)
                vectors.update(x.iloc[:2].to_dict("list"))
                offset = x.market.to_numpy() if task == "moneyline" else np.zeros(len(x))
                for family, engine, params in [("xgb", trees, dict(trees.CONFIGS["xgb-1"], min_child_weight=1)),
                                               ("neural", neural, neural.CONFIGS["n8"])]:
                    expected[family, task] = engine.predict_variant(
                        x, np.arange(32) % 2, x.iloc[:2], offset, offset[:2], params,
                        save=dest / "sample" / family / task)
                    manifest["models"].setdefault(family, {})[task] = dict(columns=names)
            (dest / "models.json").write_text(json.dumps(manifest))
            features = pd.DataFrame(vectors)
            reports = features[injuries.COLUMNS]
            players = features.filter(regex="^(rot_|form_)")
            frame = pd.DataFrame({"Days-Rest-Home": [2]*3, "Days-Rest-Away": [2]*3})
            base = features.drop(columns=list(reports) + list(players))
            info = dict(status="eligible", home_gap=1, away_gap=1, published="p", fetched="f",
                        matched=4, digest="d")
            audit = pd.DataFrame([info, info, dict(status="missing report")])
            row = dict(home="BOS", away="NYK", total=220, model="standard", decision="PASS",
                       observed="2025-11-14T21:45:00Z", tip="2025-11-15T00:00:00Z", home_odds=-110, away_odds=-110)
            with patch.object(injuries.availability, "build_reports", return_value=(reports, audit, None, None)), \
                    patch.object(pm, "history", return_value=players) as history:
                output = injuries.apply([row, dict(row, total=None), row], frame, date(2025, 11, 14),
                                        path=dest / "models.json", bundle_path=path / "forecast.json",
                                        families=pm.FAMILIES, base=base)
                history.assert_called_once()
                self.assertFalse(history.call_args.kwargs["rounded_transfers"])
            for i, family in enumerate(pm.FAMILIES):
                self.assertAlmostEqual(output[i]["over_probability"], expected[family, "total"][0], places=6)
                self.assertAlmostEqual(output[i+2]["home_probability"], expected[family, "moneyline"][1], places=6)
                self.assertIsNone(output[i+2]["over_probability"])
            self.assertEqual(output[4:], [dict(row, injury_status="missing report")])
