"""Offline official feed fixtures and time-travel checks."""
from datetime import datetime
import hashlib
import json
import sqlite3
import unittest
from unittest.mock import patch

from src.Players.http import FeedError
from src.Players.identity import team_id
from src.Players.nba_reports import _parse_official_injury_text, parse_lineups, parse_pdf
from src.Players.reports import (
    availability_as_of, import_report, parse_snapshot, refresh_reports, roster_intervals,
)
from src.Players.store import connect, initialize

DAY = "2026-12-25"
BEFORE = DAY + "T20:00:00Z"
CUTOFF = DAY + "T21:00:00Z"
AFTER = DAY + "T22:00:00Z"
TIP = DAY + "T23:00:00Z"
BOS, MIA = team_id("BOS"), team_id("MIA")
PDF = """Injury Report: 12/25/26 03:00 PM
Game Date Game Time Matchup Team Player Name Current Status Reason
12/25/2026 06:00 (ET) MIA@BOS Miami Heat NOT YET SUBMITTED
Injury/Illness - Left Knee
Boston Celtics Player, Alex Questionable
Soreness
Reserve, Jr., Sam Out G League - Two-Way
Other, Tim Available 15-minute limit
08:00 (ET) OKC@MIN Oklahoma CityThunder Test, Robin Probable Illness
12/26/2026 01:00 (ET) LAL@BOS Los Angeles Lakers Other, Pat Out Rest
Page 1 of 1"""


def lineup_fixture():
    def team(tid, offset, status):
        return {"teamId": tid, "players": [
            {"personId": n + offset, "teamId": tid,
             "playerName": "Álex Player" if n == 1 else f"Player {n}",
             "lineupStatus": status, "position": pos,
             "rosterStatus": "Inactive" if n == 7 else "Active",
             "timestamp": "2026-12-25T11:20:00"}
            for n, pos in enumerate(("PG", "SG", "SF", "PF", "C", "", ""), 1)
        ]}
    return {"games": [{"gameId": "0022600001", "gameStatus": 1, "gameStatusText": "6:00 pm ET",
                       "homeTeam": team(BOS, 0, "Confirmed"), "awayTeam": team(MIA, 10, "Expected")}]}


def envelope(records, published=BEFORE, **kwargs):
    body = dict(game_date=DAY, published_at=published, records=records, **kwargs)
    artifact = dict(content=json.dumps(body).encode(), source_url="fixture", parser_version="test")
    return dict(body, _artifact=artifact)


class Availability(unittest.TestCase):
    def setUp(self):
        self.con = connect(":memory:")
        self.addCleanup(self.con.close)

    def replay(self, when=CUTOFF, **kwargs):
        return availability_as_of(self.con, DAY, when, TIP, **kwargs)

    def save(self, records, kind="injuries", fetched=BEFORE, **kwargs):
        return import_report(self.con, envelope(records, **kwargs), kind, "test", fetched)

    def test_pdf_rows_and_reason(self):
        records, complete = _parse_official_injury_text(PDF, DAY)
        self.assertEqual(complete, sorted([BOS, team_id("OKC")]))
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["reason"], "Injury/Illness - Left Knee Soreness")
        self.assertEqual(records[1]["player_name"], "Sam Reserve Jr.")
        self.assertEqual(records[1]["assignment"], "TWO_WAY")
        self.assertEqual(records[2]["minutes_limit"], 15)
        with patch("pypdf.PdfReader") as reader:
            page = reader.return_value.pages.__iter__
            page.return_value = [reader.return_value.page]
            reader.return_value.metadata = None
            reader.return_value.page.extract_text.return_value = "\n".join(reversed(PDF.splitlines()))
            parsed = parse_pdf(b"%PDF-fixture", DAY)
            self.assertEqual(parsed["records"], records)
            self.assertEqual(parsed["published_at"].timestamp(), datetime.fromisoformat(BEFORE).timestamp())

    def test_two_diagnoses_must_align_in_the_reason_column(self):
        pad = " " * 72
        start = ("12/25/2026 06:00 (ET) MIA@BOS Miami Heat NOT YET SUBMITTED\n"
                 + pad + "Injury/Illness- Right Hamstring\nBoston Celtics Player, Alex Questionable\n")
        for suffix in ("Strain,Left Ankle Sprain", "Strain, LeftAnkle  Sprain"):
            text = start + pad + suffix + "\nReserve, Tim Out Illness"
            rows, complete = _parse_official_injury_text(text, DAY)
            self.assertEqual(complete, [BOS])
            self.assertEqual([r["player_name"] for r in rows], ["Alex Player", "Tim Reserve"])
            self.assertEqual(rows[0]["reason"], "Injury/Illness- Right Hamstring " + " ".join(suffix.split()))
            self.assertEqual(rows[1]["reason"], "Illness")
        for tail in ("Strain, Left Ankle Sprain", pad + "Unknown, Player",
                     pad + "Strain, Left Ankle Sprain Mystery", "Soreness\n" + pad + "Strain, Left Ankle Sprain",
                     "Miami Heat " + pad + "Strain, Left Ankle Sprain"):
            with self.subTest(tail=tail), self.assertRaisesRegex(ValueError, "Unrecognized NBA injury row"):
                _parse_official_injury_text(start + tail, DAY)

    def test_live_and_research_distinguish_receipt_publication_and_effective_time(self):
        player = dict(team="BOS", player_id="nba:1", status="Questionable")
        self.save([player], complete_teams=[BOS])
        original = self.replay()
        self.save([dict(player, status="Out")], fetched=AFTER, published=DAY + "T20:30:00Z")
        self.assertEqual(original, self.replay())
        historical = self.replay(research=True)
        self.assertEqual(historical["mode"], "research")
        self.assertEqual(historical["changes"][0]["previous"], "QUESTIONABLE")
        self.assertEqual(historical["changes"][0]["status"], "OUT")
        self.assertEqual(len(self.replay(AFTER)["changes"]), 1)
        self.save([dict(player, status="Probable")], fetched=AFTER, published=AFTER, effective_at=BEFORE)
        self.save([dict(player, status="Active")], effective_at=AFTER)
        self.assertEqual(historical, self.replay(research=True))
        self.assertEqual(original, self.replay())
        self.assertEqual(original["teams"][MIA]["injuries"]["status"], "UNKNOWN")

    def test_pregame_lineups_positions_crosswalk_and_completeness(self):
        sample = lineup_fixture()
        data = json.dumps(sample).encode()
        records, complete = _parse_official_injury_text(PDF, DAY)
        with patch("src.Players.reports.official_injury_snapshot",
                   return_value=(envelope(records, complete_teams=complete), BEFORE)), \
                patch("src.Players.nba_reports.utc_now", return_value=datetime.fromisoformat(CUTOFF)), \
                patch("src.Players.nba_reports.get_json_with_metadata", return_value=(sample, data, {})) as get:
            self.assertEqual(refresh_reports(self.con, DAY)["lineups"]["records"], 10)
            get.assert_called_once()
        replay = self.replay()["teams"]
        self.assertEqual(replay[BOS]["lineups"]["status"], "CONFIRMED")
        self.assertEqual(replay[MIA]["lineups"]["status"], "PROJECTED")
        self.assertIsNone(replay[BOS]["lineups"]["published_at"])
        self.assertEqual(replay[BOS]["rosters"]["status"], "PARTIAL")
        self.assertEqual(len(replay[BOS]["rosters"]["records"]), 7)
        self.assertEqual(replay[BOS]["rosters"]["records"][-1]["status"], "INACTIVE")
        self.assertEqual(replay[BOS]["injuries"]["records"][0]["player_id"], "nba:1")
        self.assertIsNone(replay[BOS]["injuries"]["records"][1]["player_id"])
        self.assertEqual(replay[BOS]["injuries"]["status"], "PARTIAL")
        earlier = self.replay(BEFORE, research=True)["teams"][BOS]
        self.assertEqual(earlier["lineups"]["status"], "UNKNOWN")
        self.assertIsNone(earlier["injuries"]["records"][0]["player_id"])
        blobs = dict(self.con.execute("SELECT * FROM player_report_artifacts"))
        self.assertEqual(len(blobs), 2)
        self.assertEqual(blobs[hashlib.sha256(data).hexdigest()], data)

    def test_post_tip_game_and_malformed_identifiers_excluded(self):
        payload = lineup_fixture()
        for status, when in [(3, BEFORE), (2, BEFORE), (1, TIP)]:
            payload["games"][0]["gameStatus"] = status
            with self.assertRaises(FeedError):
                parse_lineups(payload, DAY, datetime.fromisoformat(when))
        for rows in [[{"player_id": "other:1", "team": "MIA"}],
                     [{"player_id": "nba:1", "team": "MIA"}] * 2,
                     [{"player_name": "Alex", "team": "BOS", "minutes_limit": 60}]]:
            with self.assertRaises(ValueError):
                parse_snapshot(envelope(rows), "injuries", "test", BEFORE)

    def test_ambiguity_and_absence_do_not_invent_status_or_identity(self):
        player = dict(team="BOS", player_name="Alex Player")
        self.save([dict(player, player_id=f"nba:{i}") for i in (1, 2)], "rosters")
        self.save([dict(player, status="Questionable")])
        team = self.replay()["teams"][BOS]
        self.assertIsNone(team["injuries"]["records"][0]["player_id"])
        self.save([], published=CUTOFF, fetched=CUTOFF)
        self.assertEqual(self.replay()["teams"][BOS]["injuries"]["status"], "UNKNOWN")
        self.assertEqual(self.replay()["changes"], [])

    def test_roster_change_does_not_rewrite_prior_interval(self):
        p = dict(team="BOS", player_id="nba:1", assignment="TWO_WAY")
        self.save([p], "rosters")
        self.save([dict(p, team="MIA", transaction="TRADE")], "rosters", fetched=AFTER,
                  published=None)
        earlier = roster_intervals(self.con, DAY, CUTOFF)
        self.assertEqual(len(earlier), 1)
        self.assertIsNone(earlier[0]["effective_to"])
        later = roster_intervals(self.con, DAY, AFTER)
        self.assertEqual(later[0]["effective_to"], later[1]["effective_from"])
        self.assertEqual(later[1]["team_id"], MIA)

    def test_bad_times_rejected(self):
        for when in (TIP, DAY, DAY + "T20:00:00"):
            with self.assertRaises(ValueError):
                self.replay(when)
        with self.assertRaises(ValueError):
            self.save([], published=AFTER, fetched=BEFORE)
        with self.assertRaises(ValueError):
            self.replay("20261225")
        with self.assertRaises(ValueError):
            availability_as_of(self.con, "20261225", BEFORE, TIP)
        with self.assertRaises(ValueError):
            availability_as_of(self.con, DAY, CUTOFF, "2026-12-26T06:00:00Z")
        late = availability_as_of(self.con, DAY, CUTOFF, "2026-12-26T03:00:00Z")
        self.assertEqual(late["game_date"], DAY)

    def test_malformed_pdf_cannot_disable_lineup_ingestion(self):
        with patch("src.Players.nba_reports.utc_now", return_value=datetime.fromisoformat(CUTOFF)), \
                patch("src.Players.nba_reports.get_bytes", return_value=(b"<html/>", {})), \
                patch("src.Players.nba_reports.get_json_with_metadata", return_value=(lineup_fixture(), b"{}", {})):
            result = refresh_reports(self.con, DAY)
        self.assertEqual(result["injuries"]["status"], "unavailable")
        self.assertEqual(result["rosters"]["status"], "updated")

    def test_historical_slot_preserves_real_receipt_and_never_backfills_lineups(self):
        records, complete = _parse_official_injury_text(PDF, DAY)
        report = envelope(records, complete_teams=complete)
        with patch("src.Players.nba_reports.utc_now", return_value=datetime.fromisoformat(AFTER)), \
                patch("src.Players.nba_reports.get_bytes", return_value=(b"body", {})) as fetch, \
                patch("src.Players.nba_reports.parse_pdf", return_value=report), \
                patch("src.Players.reports.nba_daily_lineups_snapshot") as lineups:
            result = refresh_reports(self.con, DAY, report_at=BEFORE)
        self.assertEqual(list(result), ["injuries"])
        lineups.assert_not_called()
        self.assertTrue(fetch.call_args.args[0].endswith("2026-12-25_03_00PM.pdf"))
        self.assertEqual(self.replay()["teams"][BOS]["injuries"]["status"], "UNKNOWN")
        self.assertTrue(self.replay(research=True)["teams"][BOS]["injuries"]["records"])

    def test_duplicate_and_failed_fetches_preserve_evidence_and_log_date(self):
        self.save([], complete_teams=[BOS])
        self.save([], complete_teams=[BOS])
        with patch("src.Players.reports.official_injury_snapshot", side_effect=FeedError("missing")), \
                patch("src.Players.reports.nba_daily_lineups_snapshot", side_effect=FeedError("missing")):
            outcome = refresh_reports(self.con, DAY)
            self.assertTrue(all(value["status"] == "unavailable" for value in outcome.values()))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM player_report_snapshots").fetchone()[0], 1)
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM player_ingest_runs WHERE success=0 "
                                          "AND scope LIKE ?", (DAY + "/%",)).fetchone()[0], 3)

    def test_legacy_archive_fails_before_new_tables_created(self):
        legacy = sqlite3.connect(":memory:")
        self.addCleanup(legacy.close)
        legacy.execute("CREATE TABLE player_game_logs (game_id TEXT)")
        with self.assertRaisesRegex(ValueError, "Legacy"):
            initialize(legacy)
        self.assertEqual(legacy.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0], 1)
