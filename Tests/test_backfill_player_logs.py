"""Offline checks for batching the validated NBA-only importer."""
import contextlib
import io
import json
import sys
import unittest
from unittest.mock import Mock, call, patch

from scripts import backfill_player_logs as batch


class BackfillPlayerLogs(unittest.TestCase):
    def test_inclusive_range_with_partial_and_failed_phases(self):
        con = object()
        results = [{"quarantined": 2}, batch.FeedError("feed unavailable"),
                   {"quarantined": 0}, {"quarantined": 0}]
        with patch.object(batch, "ingest_season", side_effect=results) as ingest, \
                patch.object(batch.time, "sleep") as sleep:
            rows = list(batch.backfill(con, 2022, 2023))
        self.assertEqual(ingest.call_args_list, [
            call(con, "2023-24", "Regular Season"), call(con, "2023-24", "Playoffs"),
            call(con, "2022-23", "Regular Season"), call(con, "2022-23", "Playoffs")])
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual([r["status"] for r in rows], ["partial", "failed", "ok", "ok"])
        self.assertEqual(rows[0]["quarantined"], 2)
        self.assertEqual(rows[1]["error"], "feed unavailable")

    def test_invalid_ranges_do_not_fetch(self):
        with patch.object(batch, "ingest_season") as ingest:
            for years in [(2024, 2023), (1930, 1940), (2022, 9999)]:
                with self.subTest(years=years), self.assertRaises(ValueError):
                    list(batch.backfill(None, *years))
        ingest.assert_not_called()

    def test_cli_restricts_phase_and_signals_quarantine(self):
        argv = ["backfill_player_logs.py", "--first-year", "1999", "--last-year", "1999",
                "--season-type", "Playoffs"]
        output, db = io.StringIO(), Mock()
        with patch.object(sys, "argv", argv), patch.object(batch, "connect", return_value=db), \
                patch.object(batch, "ingest_season", return_value={"quarantined": 1}) as ingest, \
                contextlib.redirect_stdout(output):
            self.assertEqual(batch.main(), 1)
        ingest.assert_called_once_with(db, "1999-00", "Playoffs")
        db.close.assert_called_once()
        self.assertEqual(json.loads(output.getvalue())["status"], "partial")
