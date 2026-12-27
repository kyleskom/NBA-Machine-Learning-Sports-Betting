"""Offline late-report, starter receipt and projection checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.Players.identity import team_id
from src.Players.nba_reports import _parse_official_injury_text
from src.Players.reports import import_report
from src.Players.store import connect, timestamp
from src.forecast import late_lineups as late

DAY = "2025-11-14"
HOME, AWAY = team_id("BOS"), team_id("MIA")
DECISION = DAY + "T18:45:00-05:00"
TIP = DAY + "T19:00:00-05:00"


class TestLateInjuries(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "reports.sqlite"
        self.db = connect(self.path)
        self.addCleanup(self.db.close)
        self.rows = pd.DataFrame([dict(Date=DAY, Home="BOS", Away="MIA", tip=timestamp(TIP),
                                       cutoff=timestamp(DAY + "T16:45:00-05:00"))], index=[42])

    def save(self, kind, records, fetched, published=None):
        source = "nba_official_pdf" if kind == "injuries" else "nba_daily_lineups"
        payload = dict(game_date=DAY, records=records, complete_teams=[HOME, AWAY],
                       published_at=published, _artifact=dict(
                           source_url="fixture", content=b"source", parser_version="test"))
        import_report(self.db, payload, kind, source, fetched)

    def test_confirmations_require_receipt_and_five_players(self):
        records, players = [], []
        for team, start, status in [(HOME, 1, "Confirmed"), (AWAY, 11, "Projected")]:
            for n in range(start, start + 5):
                records.append(dict(team_id=team, player_id=f"nba:{n}", game_id="nba:0022500001",
                                    status=status))
                players.append(dict(team=team, pid=f"nba:{n}", Date=DAY, minutes=30.))
        self.save("lineups", records, DECISION)
        self.save("lineups", records[1:], DAY + "T18:50:00-05:00")
        for minute, status in [(30, "Questionable"), (44, "Out"), (46, "Available")]:
            self.save("injuries", [dict(team_id=HOME, player_name="Test Player", status=status)],
                      DAY + f"T18:{minute}:00-05:00", DAY + "T18:30:00-05:00")

        def check(at):
            return late.starter_check(self.rows, at, pd.DataFrame(players), self.path)

        before = check(DAY + "T18:44:59-05:00")
        self.assertEqual(before.lineup_status.tolist(), ["UNKNOWN", "UNKNOWN"])
        current = check(DECISION)
        self.assertEqual(current.lineup_status.tolist(), ["CONFIRMED", "PROJECTED"])
        self.assertEqual(current.starter_overlap[0], 5)
        self.assertEqual(current.starter_minutes[0], 150)
        self.assertTrue(pd.isna(current.starter_overlap[1]))
        self.assertEqual(current.late_outs[0], 1)
        self.assertEqual(current.late_active[0], 0)
        self.assertTrue(check(DAY + "T18:50:00-05:00").starter_overlap.isna().all())
        with self.assertRaisesRegex(ValueError, "precede tip"):
            check(TIP)

    def test_archive_timing_unknowns_and_alignment(self):
        path = self.path.with_suffix(".csv")
        rows = pd.concat([self.rows, self.rows.assign(Home="NYK", Away="BKN")], ignore_index=True)
        data = rows.assign(status="eligible", decision_at=timestamp(DECISION),
                           published=timestamp(DAY + "T18:30:00-05:00"),
                           fetched=timestamp("2026-12-26T13:00:00Z"), digest="c"*64)
        data.loc[1, "status"] = "missing report"
        data.loc[0, late.FEATURES] = 0.
        data.to_csv(path, index=False)
        result = late.load(rows, path)
        self.assertEqual(result.late_covered.tolist(), [1, 0])
        self.assertTrue(result.loc[1, late.FEATURES].isna().all())
        with self.assertRaisesRegex(ValueError, "match archived"):
            late.load(rows.iloc[::-1], path)
        for field, value in [("published", "2025-11-14T18:31:00"),
                             ("published", "2025-11-14T23:46:00Z"),
                             ("fetched", "2025-11-14T23:29:59Z"),
                             ("decision_at", "2025-11-14T21:45:00Z"), ("digest", "test")]:
            with self.subTest(field=field, value=value):
                data.assign(**{field: value}).to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    late.load(rows, path)

    def test_wrapped_pdf_diagnosis_must_retain_page_evidence(self):
        pad = " " * 110
        text = ("12/18/2023 07:00 (ET) BOS@MIA Boston Celtics Player, Alex Out "
                "Injury/Illness -Left Knee, Heel; Left\nPage 2 of 10\n"
                "Injury Report: 12/18/23 06:30 PM\n" + pad + "Knee Bone Bruise, Left Heel\n"
                + pad + "Contusion\nReserve, Tom Available")
        records, _ = _parse_official_injury_text(text, "2023-12-18")
        self.assertEqual(len(records), 2)
        self.assertTrue(records[0]["reason"].endswith("Knee Bone Bruise, Left Heel Contusion"))
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            _parse_official_injury_text(text.replace("Contusion", "Player"), "2023-12-18")
