"""Offline fixtures for the independent, receipt-aware calendar."""
from contextlib import closing
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from src.forecast.calendar_v2 import Calendar, load
from src.Players.identity import team_id
from src.Players.store import game_fingerprint, initialize, NUMERIC, timestamp


RECEIVED = "2024-11-04T02:00:00+00:00"  # Nov 3 in Eastern time.
OBSERVED = datetime.fromisoformat(RECEIVED)


class CalendarTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "player observations.sqlite"
        with closing(sqlite3.connect(self.path)) as db:
            initialize(db)

    def execute(self, sql, values=()):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(sql, values)

    def game(self, number=1, day="2024-11-01", *, phase="Regular Season", marker=True, source="nba", ot=0):
        game = f"nba:00{2 if phase == 'Regular Season' else 4}24{number:05}"
        with closing(sqlite3.connect(self.path)) as db, db:
            for team, opp, side, points in (("OKC", "BKN", "HOME", 20), ("BKN", "OKC", "AWAY", 18)):
                for player in range(5):
                    row = dict.fromkeys(NUMERIC, 0)
                    row.update(GAME_ID=game, PLAYER_ID=f"{side}{player}", TEAM_ID=team_id(team),
                               TEAM_NAME=team, OPPONENT_TEAM_ID=team_id(opp), PLAYER_NAME="Player",
                               GAME_DATE=day, SEASON="2024-25", SEASON_TYPE=phase, HOME_AWAY=side,
                               SOURCE=source, FETCHED_AT=timestamp(RECEIVED), RAW_JSON="{}",
                               MIN=48 + 5 * ot, PTS=points, FGM=points // 2)
                    columns = ",".join(row)
                    params = ",".join("?" for _ in row)
                    db.execute(f"INSERT INTO player_game_logs ({columns}) VALUES ({params})", tuple(row.values()))
            if marker:
                db.row_factory = sqlite3.Row
                rows = db.execute("SELECT * FROM player_game_logs WHERE GAME_ID=? ORDER BY PLAYER_ID", (game,))
                digest = game_fingerprint(map(dict, rows))
                db.execute("INSERT INTO player_game_finals VALUES (?, ?, ?)", (game, ot, digest))
        return game

    def neutral(self, *, mismatch=False):
        base = dict(GAME_ID="0022400147", GAME_DATE="2024-11-02", SEASON_ID="22024", FG3M=0, FTM=0)
        players, teams = [], []
        for tid, opp, points, outcome in (("MIA", "WAS", 20, "W"), ("WAS", "MIA", 18, "L")):
            row = dict(base, TEAM_ID=team_id(tid), MATCHUP=f"{tid} @ {opp}", WL=outcome)
            teams.append(dict(row, PTS=5 * points, FGM=5 * points // 2, MIN=240))
            for _ in range(5):
                players.append(dict(row, PLAYER_ID=len(players) + 1, PTS=points, FGM=points // 2, MIN=48))
        if mismatch:
            players[0]["PTS"] += 1
        self.execute("INSERT INTO player_game_quarantine VALUES (?,?,?,?,?)",
                     (timestamp(RECEIVED), "2024-25/Regular Season", base["GAME_ID"],
                      "Inconsistent home/away sides", json.dumps([players, teams])))

    def test_aliases_and_postponement_without_odds_or_schedule(self):
        self.game(day="2024-11-01")
        self.game(2, "2024-11-04")
        # A listed but unplayed date cannot reset rest.
        self.game(3, "2024-11-03", marker=False)
        self.game(4, "2024-11-02", source="other")
        cal = load(self.path)
        self.assertEqual(len(cal.games), 2)
        self.assertEqual(cal.last_day, "2024-11-04")
        self.assertIsNone(cal.final("SEA", "NJN", "2024-11-03"))
        self.assertIsNone(cal.final("NJN", "SEA", "2024-11-04"))
        result = cal.final("Seattle SuperSonics", team_id("NJN"), date(2024, 11, 4))
        self.assertEqual((result.home_points, result.away_points), (100, 90))
        self.assertEqual(cal.rest("New Jersey Nets", result.day), 3)
        self.assertEqual(cal.rest("OKC", "2024-11-05"), 1)
        self.assertEqual(cal.rest("OKC", "2024-12-02"), 7)
        self.assertIsNone(cal.rest("BKN", "2024-11-01"))
        self.assertIsNone(cal.rest("LAL", "2024-11-03"))
        with self.assertRaisesRegex(ValueError, "Unknown NBA team"):
            cal.previous("TBD", result.day)

    def test_season_counts_inclusive_and_prior_history_across_playoffs(self):
        self.game(day="2025-04-12")
        self.game(2, "2025-04-18", phase="Playoffs")
        self.game(3, "2025-04-20", phase="Playoffs")
        cal = load(self.path)
        self.assertEqual(cal.count("OKC", "2024-25", "2025-04-11"), 0)
        self.assertEqual(cal.count("SEA", "2024-25", "2025-04-20"), 1)
        self.assertEqual(cal.count("OKC", "2024-25", "2025-04-18", "Playoffs"), 1)
        self.assertEqual(cal.count("BKN", "2024-25", "2025-04-20", "Playoffs"), 2)
        self.assertEqual(cal.rest("OKC", "2025-04-18"), 6)
        self.assertEqual(cal.rest("OKC", "2025-04-20"), 2)
        self.assertEqual(cal.previous("OKC", "2025-04-20").season_type, "Playoffs")

    def test_overtime_counts_once_and_requires_all_extra_minutes(self):
        self.game(ot=1)
        cal = load(self.path)
        self.assertEqual(cal.rest("BKN", "2024-11-02"), 1)
        self.assertEqual(cal.count("BKN", "2024-25", "2024-11-02"), 1)
        self.execute("UPDATE player_game_logs SET MIN=48")
        with self.assertRaisesRegex(ValueError, "Incomplete minutes"):
            load(self.path)

    def test_cutoff_requires_whole_box_and_prior_eastern_date(self):
        self.game()
        self.game(2, "2024-11-02")
        self.game(3, "2024-11-03")
        self.game(4, "2024-11-04")
        later = OBSERVED + timedelta(microseconds=1)
        self.execute("UPDATE player_game_logs SET FETCHED_AT=? WHERE PLAYER_ID='HOME1' AND GAME_DATE='2024-11-02'",
                     (timestamp(later),))
        self.assertEqual(len(load(self.path).games), 4)
        self.assertEqual(load(self.path, observed=OBSERVED).last_day, "2024-11-01")
        self.assertEqual(load(self.path, observed=later).last_day, "2024-11-02")
        self.assertIsNone(load(self.path, observed=OBSERVED - timedelta(seconds=1)).last_day)
        with self.assertRaisesRegex(ValueError, "timezone"):
            load(self.path, observed=datetime(2024, 11, 4))

    def test_future_changes_cannot_alter_previous_history(self):
        self.game()
        before = load(self.path)
        self.game(2, "2024-11-02")
        self.game(3, "2024-11-03")
        after = load(self.path)
        self.assertEqual(before.previous("OKC", "2024-11-02"), after.previous("OKC", "2024-11-02"))
        self.assertEqual(after.count("BKN", "2024-25", "2024-11-01"), 1)

    def test_neutral_appearances_are_never_labels(self):
        self.neutral()
        self.neutral()  # Repeated quarantine receipts do not double-count the date.
        self.assertFalse(load(self.path, observed=OBSERVED - timedelta(seconds=1)).neutral)
        cal = load(self.path, observed=OBSERVED)
        self.assertEqual((len(cal.neutral), len(cal.games), len(cal.gaps)), (2, 0, 0))
        self.assertEqual(cal.rest("MIA", "2024-11-03"), 1)
        self.assertEqual(cal.count("WAS", "2024-25", "2024-11-02"), 1)
        mia, = cal.appearances("MIA", "2024-25")
        self.assertEqual((mia.side, mia.points, mia.opponent_points), (None, 100, 90))
        self.assertIsNone(cal.final("MIA", "WAS", mia.day))
        self.assertIsNone(cal.final("WAS", "MIA", mia.day))

    def test_disputed_neutral_points_remain_a_gap(self):
        self.neutral(mismatch=True)
        cal = load(self.path)
        self.assertFalse(cal.neutral)
        self.assertIsNone(cal.previous("MIA", "2024-11-03"))
        gap, = cal.gaps
        self.assertEqual(gap.day, "2024-11-02")
        self.assertEqual(set(gap.teams), {team_id("MIA"), team_id("WAS")})

    def test_partial_quarantine_receipts_preserve_all_uncertain_rest_dates(self):
        for day in ("2024-11-01", "2024-11-02"):
            players = [dict(GAME_DATE=day, TEAM_ID=team_id(team)) for team in ("MIA", "WAS")]
            players.append(dict(GAME_DATE=day, TEAM_ID=12345))
            # Only one team aggregate arrived. Neither team's rest is certain.
            self.execute("INSERT INTO player_game_quarantine VALUES (?,?,?,?,?)", (
                timestamp(RECEIVED), "2024-25/Regular Season", "0022400147",
                "Expected two distinct NBA teams", json.dumps([players, players[:1]])))
        cal = load(self.path, observed=OBSERVED)
        self.assertEqual([g.day for g in cal.gaps], ["2024-11-01", "2024-11-02"])
        for gap in cal.gaps:
            self.assertEqual(set(gap.teams), {team_id("MIA"), team_id("WAS")})
        self.assertIsNone(cal.previous("WAS", "2024-11-03"))
        self.neutral()
        self.assertFalse(load(self.path).gaps)

    def test_rejects_conflicting_sides_and_duplicate_identifiers(self):
        self.game()
        cal = load(self.path)
        with self.assertRaisesRegex(ValueError, "Duplicate NBA final"):
            Calendar(cal.games * 2)
        self.game(2)
        with self.assertRaisesRegex(ValueError, "same day"):
            load(self.path)
        self.execute("UPDATE player_game_logs SET HOME_AWAY='HOME'")
        with self.assertRaisesRegex(ValueError, "Inconsistent verified"):
            load(self.path)

    def test_final_marker_cannot_mask_truncated_or_edited_box(self):
        self.game()
        self.execute("UPDATE player_game_logs SET PTS=21 WHERE PLAYER_ID='HOME0'")
        with self.assertRaisesRegex(ValueError, "invalid scoring"):
            load(self.path)
        self.execute("DELETE FROM player_game_logs WHERE PLAYER_ID='HOME0'")
        with self.assertRaisesRegex(ValueError, "Incomplete minutes"):
            load(self.path)

    def test_fingerprint_reproduces_ingestion_and_excludes_receipt_metadata(self):
        original = [dict(PLAYER_ID="nba:1", PTS=20, MIN_SCALE=1, RAW_JSON="{}")]
        expected = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
        stored = dict(original[0], PTS=20.0, MIN_SCALE=1.0, FETCHED_AT=RECEIVED, RAW_JSON='{"extra": 1}')
        self.assertEqual(game_fingerprint([stored]), expected)
        self.assertNotEqual(game_fingerprint([dict(stored, PTS=20.5)]), expected)

    def test_balanced_score_edit_and_empty_box_cannot_replace_a_verified_final(self):
        self.game()
        self.execute("UPDATE player_game_logs SET PTS=PTS+2, FGM=FGM+1 WHERE PLAYER_ID='HOME0'")
        self.assertFalse(load(self.path, observed=OBSERVED - timedelta(seconds=1)).games)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load(self.path)
        self.execute("DELETE FROM player_game_logs")
        with self.assertRaisesRegex(ValueError, "Missing player rows"):
            load(self.path)

    def test_archive_is_read_only_and_missing_source_is_not_created(self):
        self.game()
        original = self.path.read_bytes()
        load(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        missing = self.path.parent / "missing.sqlite"
        with self.assertRaises(FileNotFoundError):
            load(missing)
        self.assertFalse(missing.exists())
