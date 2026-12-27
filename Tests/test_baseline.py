"""Phase 1 checks should work without any private observations or provider access."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.forecast import ROOT, baseline, permissions


class FreeDataTests(unittest.TestCase):
    def test_private_research_requires_explicit_free_rights_for_every_source(self):
        sources = permissions.load()
        allowed = {"propline", "the_odds_api", "sharpapi"}
        for use in ("archive", "train", "paper"):
            permissions.require_free(sources, allowed, use)
            for blocked in set(sources) - allowed | {"unknown"}:
                with self.subTest(use=use, blocked=blocked), self.assertRaises(PermissionError):
                    permissions.require_free(sources, ["propline", blocked], use)
        with self.assertRaises(PermissionError):
            permissions.require_free(sources, allowed, "redistribute")
        with self.assertRaises(ValueError):
            permissions.require_free(sources, [], "train")
        with self.assertRaises(ValueError):
            permissions.require_free(sources, allowed, "wager")
        paid = dict(sources["propline"], access="restricted")
        with self.assertRaises(PermissionError):
            permissions.require_free({"paid": paid}, ["paid"], "train")

    def test_register_covers_tracked_data_and_blocks_legacy_promotion(self):
        sources = permissions.load()
        evidence = {path for entry in sources.values() for path in entry["evidence"]
                    if not path.startswith("https://")}
        self.assertFalse([name for name in evidence if not (ROOT / name).is_file()])
        files = baseline.read(ROOT / baseline.LOCK)["files"]
        self.assertFalse({name for name in files if name.startswith("Data/")} - evidence)
        review = baseline.source_review(ROOT)
        for model, inputs in review["inputs"].items():
            self.assertTrue(set(inputs) <= sources.keys())
            self.assertIn("model_bundles", review["blocked_inputs"][model]["paper"])
        self.assertEqual(review["real_money"], "PASS")

    def test_missing_permission_or_evidence_fails_validation(self):
        for field, value in (("uses", {"train": "allowed"}), ("evidence", []), ("access", "paid")):
            entry = dict(permissions.load()["propline"], **{field: value})
            with patch.object(permissions.json, "loads", return_value={"version": 1, "sources": {"x": entry}}):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    permissions.load()


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.db = self.root / baseline.MARKETS
        self.db.parent.mkdir()
        self.dest = baseline.snapshot_dir(self.root, "test-1")

    def test_snapshot_is_independent_and_cannot_be_overwritten(self):
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("CREATE TABLE observed (id INTEGER)")
        with baseline.stable_database(self.db) as stream:
            report = {"version": 1, "files": {baseline.MARKETS: baseline.digest(self.db, stream)}}
            baseline.save(self.dest, self.root, report, {baseline.MARKETS: stream})
        self.db.write_bytes(b"new observations")
        self.assertEqual(baseline.run(self.root, "verify", "test-1"), report)
        with self.assertRaises(FileExistsError):
            baseline.save(self.dest, self.root, report, {})
        extra = self.dest / "unexpected"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "inventory"):
            baseline.verify(self.dest)
        extra.unlink()
        (self.dest / baseline.MARKETS).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "market_observations"):
            baseline.verify(self.dest)
        (self.dest / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            baseline.verify(self.dest)

    def test_no_snapshot_published_when_source_changes(self):
        self.db.write_bytes(b"initial")
        report = {"files": {baseline.MARKETS: baseline.digest(self.db)}}
        self.db.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Evidence differs"):
            baseline.save(self.dest, self.root, report, {})
        self.assertFalse((self.dest / "manifest.json").exists())

    def test_unsafe_paths_and_database_sidecars_are_rejected(self):
        for name in ("", "../outside", "x/y", "/tmp"):
            with self.assertRaises(ValueError):
                baseline.snapshot_dir(self.root, name)
        self.dest.parent.mkdir(parents=True)
        self.dest.symlink_to(self.root)
        with self.assertRaises(ValueError):
            baseline.snapshot_dir(self.root, "test-1")
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("CREATE TABLE a (id INTEGER)")
        sidecar = self.db.with_suffix(".sqlite-journal")
        sidecar.touch()
        with self.assertRaisesRegex(ValueError, "quiescent"), baseline.stable_database(self.db):
            self.fail("Concurrent database accepted")
        sidecar.unlink()
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA journal_mode=WAL")
        with self.assertRaisesRegex(ValueError, "quiescent"), baseline.stable_database(self.db):
            self.fail("WAL mode accepted")

    def test_absent_trial_is_distinct_from_incomplete_or_orphaned_evidence(self):
        registration = self.root / baseline.REGISTRATION
        registration.parent.mkdir(parents=True)
        registration.write_bytes((ROOT / baseline.REGISTRATION).read_bytes())
        key = baseline.read(registration)["trial"]
        rows = pd.DataFrame({"Date": ["2026-12-25"]})
        with patch.object(baseline.research, "frozen", return_value=(rows, None)), \
                patch.object(baseline.closing_study, "adjusted", return_value=["feature"]):
            result = baseline.trial(self.root, "digest")
            self.assertEqual(result["bundle"], "unavailable")
            self.assertEqual(result["enrolled"], 110)
            self.assertFalse(self.db.exists())
            (self.root / baseline.FORWARD / key).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "without their trial"):
                baseline.trial(self.root, "digest")
            with closing(sqlite3.connect(self.db)) as con:
                con.execute("CREATE TABLE forward_trial (id INTEGER, spec TEXT)")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                baseline.trial(self.root, "digest")

    def test_v1_policy_is_reviewed_separately_from_weights_and_data(self):
        lock = baseline.read(ROOT / baseline.LOCK)
        self.assertEqual(baseline.policy()["sha256"], lock["policy_sha256"])
        with patch.object(baseline.train, "MIN_EDGE", .01):
            with self.assertRaisesRegex(ValueError, "decision policy"):
                baseline.audit(self.root, lock, {})
