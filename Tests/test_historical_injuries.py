"""Older reports use split reason columns and can span a PDF page."""
from datetime import date
import sqlite3
import unittest
from unittest.mock import patch

import pandas as pd

from src.Players import archive, nba_reports
from src.Players.identity import team_id
from src.Players.reports import import_report
from src.Players.store import connect
from src.forecast import availability


class HistoricalInjuries(unittest.TestCase):
    def test_legacy_columns_keep_current_status_and_join_team_only_with_evidence(self):
        def row(team, name, category, reason, current, previous):
            return f"{team:<42}{name:<26}{category:<26}{reason:<30}{current:<23}{previous}"

        lines = [
            row("Game Date       Team", "Player Name", "Category", "Reason", "Current Status", "Previous Status"),
            row("04/09/2019      Minnesota", "Bayless, Jerryd", "Injury/Illness", "Right ankle", "Questionable", "Out"),
            " " * 16 + "Timberwolves",
            row("", "Covington, Robert", "Injury/Illness", "Right knee", "Out", "Available"),
            row("", "", "", "surgery, recovery", "", ""),
        ]
        records, _ = nba_reports._parse_official_injury_text("\n".join(nba_reports._legacy_page(lines)), "2019-04-09")
        self.assertEqual([r["status"] for r in records], ["Questionable", "Out"])
        self.assertEqual(records[0]["player_name"], "Jerryd Bayless")
        self.assertEqual(records[0]["team_id"], team_id("MIN"))
        self.assertIn("surgery, recovery", records[1]["reason"])
        lines[1] = lines[1].replace("Questionable", " " * 12)
        with self.assertRaisesRegex(ValueError, "current status"):
            nba_reports._legacy_page(lines)

    def test_earlier_research_slot_never_enters_default_cutoff(self):
        day = "2021-04-24"
        slot, urls = archive.slots(date.fromisoformat(day), 13)
        self.assertTrue(urls[0].endswith("_01PM.pdf"))
        db = connect(":memory:")
        self.addCleanup(db.close)
        snapshot = dict(game_date=day, records=[], published_at=slot, _artifact=dict(
            content=b"fixture", source_url=urls[0], parser_version="test"))
        import_report(db, snapshot, "injuries", "nba_official_pdf", "2026-12-25T22:00:00Z")
        self.assertFalse(availability.reports_as_published(db))
        self.assertIn(day, availability.reports_as_published(db, report_hour=13))
        self.assertFalse(availability.reports_as_published(db, received_by=slot, report_hour=13))

    def test_2019_eight_column_layout_omits_the_previous_status(self):
        for labels, fields in [(("Current Status", "Reason"), ("Available", "Injury/Illness - Hand")),
                               (("Reason", "Current Status"), ("Injury/Illness - Hand", "Available"))]:
            def row(prefix, name, left, right, previous):
                return f"{prefix:<55}{name:<30}{left:<35}{right:<35}{previous}"
            lines = [row("Game Date Game Time Matchup Team", "Player Name", *labels, "Previous Status"),
                     row("12/09/2019 07:00 (ET) LAC@IND Indiana Pacers", "Brogdon, Malcolm", *fields, "Questionable")]
            text = "\n".join(nba_reports._legacy_page(lines))
            records, _ = nba_reports._parse_official_injury_text(text, "2019-12-09")
            self.assertEqual(records[0]["status"], "Available")
            self.assertEqual(records[0]["reason"], "Injury/Illness - Hand")

    def test_extra_dates_only_use_accepted_nba_finals(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE player_game_logs (GAME_ID, GAME_DATE, SOURCE);
            CREATE TABLE player_game_finals (GAME_ID);
            INSERT INTO player_game_finals VALUES (1), (2);
            INSERT INTO player_game_logs VALUES (1, '2022-11-15', 'nba'),
                (1, '2022-11-15', 'nba'), (2, '2022-11-16', 'other'), (3, '2022-11-17', 'nba');
        """)
        start, end = date(2022, 11, 15), date(2022, 11, 18)
        with patch.object(archive, "schedule", return_value=pd.DataFrame({"Date": [str(end)]})), \
                patch.object(archive, "recover", return_value={"status": "cached"}):
            dates = list(archive.backfill(db, start, end, include_player_dates=True))
            self.assertEqual([row["day"] for row in dates], [str(end), str(start)])
            self.assertEqual(list(archive.backfill(db, start, end)), dates[:1])

    def test_diagnoses_must_remain_in_the_same_column(self):
        pad = " " * 85
        block = ("11/15/2022 06:00 (ET) MIA@BOS Boston Celtics\n"
                 + pad + "Injury/Illness - Left Knee; Bone\n"
                 + "Smith, James Questionable\n" + pad)
        records, _ = nba_reports._parse_official_injury_text(block + "Bruise, Left Heel Contusion", "2022-11-15")
        self.assertEqual(records[0]["reason"], "Injury/Illness - Left Knee; Bone Bruise, Left Heel Contusion")
        for suffix in (" Bruise, Left Heel Contusion", "Player, Tim"):
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                nba_reports._parse_official_injury_text(block + suffix, "2022-11-15")

    def test_cross_page_reason_requires_header_and_adjacent_reason_column(self):
        pad = " " * 100
        block = ("10/27/2025 07:00 (ET) BKN@HOU Brooklyn Nets Demin, Egor Out Injury/Illness -Left Plantar Fascia;\n"
                 "Page 2 of 7\nInjury Report: 10/27/25 04:30 PM\n" + pad + "Tear, Injury Management\n"
                 + pad + "Injury/Illness - Right Knee; Surgery\nHighsmith, Haywood Out")
        records, _ = nba_reports._parse_official_injury_text(block, "2025-10-27")
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["reason"], "Injury/Illness -Left Plantar Fascia; Tear, Injury Management")
        self.assertEqual(records[1]["reason"], "Injury/Illness - Right Knee; Surgery")
        for broken in (block.replace("Page 2 of 7\n", ""), block.replace("Tear,", "Unknown,"),
                       block.replace("Tear,", " Tear,")):
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                nba_reports._parse_official_injury_text(broken, "2025-10-27")
