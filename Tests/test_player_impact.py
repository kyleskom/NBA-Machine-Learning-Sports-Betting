"""Check temporal boundaries and compare the sparse fit to a direct ridge solve."""
from datetime import date, timedelta
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from src.forecast import player_impact as impact


class PlayerImpactTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "players.sqlite"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE player_game_logs (
                GAME_DATE, GAME_ID, SEASON, TEAM_ID, HOME_AWAY, PLAYER_ID, MIN, PTS, SOURCE, DID_NOT_PLAY);
            CREATE TABLE player_game_finals (game_id INTEGER PRIMARY KEY, overtimes INTEGER);
        """)
        self.start = date(2024, 1, 1)  # Monday

    def day(self, i):
        return self.start + timedelta(days=i)

    def rows(self, *offsets):
        return pd.DataFrame(dict(Date=[str(self.day(i)) for i in offsets], Home="ATL", Away="BOS"))

    def add(self, i, *, with_star=True, overtime=0, source="nba", verified=True):
        if verified:
            self.db.execute("INSERT INTO player_game_finals VALUES (?, ?)", (i, overtime))
        for side, team in enumerate(["ATL", "BOS"]):
            home = (side == i % 2)
            for j, minutes in enumerate((46, 41, 40, 39, 38, 36)):
                pid = team + str(j)
                if pid == "ATL0" and not with_star:
                    pid = "reserve"
                pts = 16
                if j == 0:
                    pts += 4 if home else 0
                    if team == "ATL":
                        pts += 16 if with_star else -12
                self.db.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                                (str(self.day(i)), i, "2023-24", team_id(team), "HOME" if home else "AWAY",
                                 pid, round(minutes * (48 + 5 * overtime) / 48), pts, source))
        self.db.commit()

    def add_boxes(self):
        for i in range(18):
            self.add(i, with_star=i % 3 != 0)
        self.db.executescript("""
            ALTER TABLE player_game_logs ADD COLUMN FGA REAL DEFAULT 16;
            ALTER TABLE player_game_logs ADD COLUMN FTA REAL DEFAULT 2;
            ALTER TABLE player_game_logs ADD COLUMN OREB REAL DEFAULT 1;
            ALTER TABLE player_game_logs ADD COLUMN TOV REAL DEFAULT 2;
            ALTER TABLE player_game_logs ADD COLUMN FETCHED_AT TEXT DEFAULT '2024-01-14T18:00:00.000000+00:00';
        """)

    def test_offense_and_defense_match_joint_adjusted_regression(self):
        self.add_boxes()
        archive = impact._read(self.path, self.day(18), two_way=True)
        monday = self.day(14).toordinal()
        beta, _ = impact._fit(archive, monday)
        # Independent dense solve using two rows per game and separate intercepts.
        x = archive.exposures[:14].toarray()
        home, away = x.clip(min=0), (-x).clip(min=0)
        design = np.block([[home, -away], [away, -home]])
        design = np.column_stack([np.repeat(np.eye(2), 14, axis=0), design])
        scores = self.db.execute("""
            SELECT SUM(PTS) FROM player_game_logs WHERE GAME_ID < 14
            GROUP BY HOME_AWAY, GAME_ID ORDER BY HOME_AWAY DESC, GAME_ID
        """)
        y = np.array([points for points, in scores]) * 100 / (6 * (16 + .44 * 2 - 1 + 2))
        weights = np.tile(np.exp2((archive.dates[:14] - monday) / impact.HALF_LIFE), 2)
        gram = design.T @ (weights[:, None] * design)
        gram[2:, 2:] += np.eye(2 * len(beta)) * impact.PENALTY
        expected = np.linalg.solve(gram, design.T @ (weights * y))[2:]
        np.testing.assert_allclose(beta, expected.reshape(2, -1).T, atol=1e-7)

    def test_two_way_cutoffs_orientation_and_missing_data(self):
        self.add_boxes()
        rows = self.rows(17, 14, 15)
        rows.index = [2, 5, 5]
        x = impact.build_two_way(rows, self.path)
        self.assertEqual(x.index.tolist(), [2, 5, 5])
        self.assertTrue(x.impact_offense.gt(0).all())
        flipped = impact.build_two_way(rows.assign(Home="BOS", Away="ATL"), self.path)
        np.testing.assert_allclose(flipped, x * [-1, -1, 1, 1])
        early = impact.build_two_way(rows, self.path, observed="2024-01-14T17:59:59Z")
        self.assertFalse(early.to_numpy().any())
        on_time = impact.build_two_way(rows, self.path, observed="2024-01-14T18:00:00Z")
        pd.testing.assert_frame_equal(x, on_time)
        self.db.execute("UPDATE player_game_logs SET PTS=200, MIN=3 WHERE GAME_ID>=14 AND PLAYER_ID='ATL0'")
        self.db.commit()
        after = impact.build_two_way(rows, self.path)
        pd.testing.assert_series_equal(x.iloc[1], after.iloc[1])
        self.assertNotAlmostEqual(x.iloc[0].impact_offense, after.iloc[0].impact_offense)

    def test_sparse_fit_matches_dense_with_unpenalized_home_advantage(self):
        for i in range(15):
            self.add(i, with_star=i % 3 != 0, overtime=int(i == 0))
        archive = impact._read(self.path, self.day(15))
        self.assertAlmostEqual(archive.margins[0], -8 * 48 / 53)
        x = archive.exposures.toarray()
        np.testing.assert_allclose(np.maximum(x, 0).sum(axis=1), 5.)
        np.testing.assert_allclose(np.minimum(x, 0).sum(axis=1), -5.)
        monday = self.day(14).toordinal()
        beta, support = impact._fit(archive, monday)
        # The synthetic archive includes a game on Monday that must not enter.
        self.assertTrue(((support > 0) & (support < 1)).all())
        design = np.column_stack([np.ones(14), x[:14]])
        weights = np.exp2((archive.dates[:14] - monday) / impact.HALF_LIFE)
        gram = design.T @ (weights[:, None] * design)
        gram[1:, 1:] += np.eye(len(beta)) * impact.PENALTY
        expected = np.linalg.solve(gram, design.T @ (weights * archive.margins[:14]))
        np.testing.assert_allclose(beta, expected[1:], atol=1e-7)

    def test_cutoff_and_future_mutations_preserve_prior_rows(self):
        for i in range(23):
            self.add(i, with_star=i % 3 != 0)
        rows = self.rows(22, 14, 13, 21)
        rows.index = [7, 1, 1, 3]
        before, groups = impact.build_impact(rows, self.path)
        self.assertEqual(before.columns.tolist(), sum(groups.values(), []))
        self.assertEqual(before.index.tolist(), rows.index.tolist())
        self.db.execute("""UPDATE player_game_logs SET PTS=PTS+70,
            PLAYER_ID='changed' || PLAYER_ID WHERE GAME_ID>=14 AND PLAYER_ID='ATL0'""")
        self.db.commit()
        after, _ = impact.build_impact(rows, self.path)
        pd.testing.assert_frame_equal(before.iloc[[1, 2]], after.iloc[[1, 2]])
        self.assertNotAlmostEqual(before.iloc[0].impact_margin, after.iloc[0].impact_margin)
        # Omitting intervening odds rows cannot erase the corresponding prior finals.
        single, _ = impact.build_impact(self.rows(14), self.path)
        np.testing.assert_allclose(single.iloc[0], before.iloc[1])

    def test_daily_rotation_updates_with_weekly_ratings_and_mirrored_teams(self):
        for i in range(14):
            self.add(i, with_star=i >= 8)
        for i in range(14, 17):
            self.add(i, with_star=False)
        rows = self.rows(14, 17)
        x, _ = impact.build_impact(rows, self.path)
        self.assertEqual(x.impact_covered.tolist(), [1, 1])
        self.assertGreater(x.impact_margin[0], x.impact_margin[1])
        self.assertGreater(x.impact_change[0], 0.)
        self.assertLess(x.impact_change[1], 0.)
        self.assertGreater(x.impact_dependency[0], x.impact_dependency[1])
        swapped, _ = impact.build_impact(rows.assign(Home="BOS", Away="ATL"), self.path)
        np.testing.assert_allclose(x.iloc[:, 1:], -swapped.iloc[:, 1:])

    def test_coverage_and_archive_gaps(self):
        empty, _ = impact.build_impact(self.rows(7), self.path)
        self.assertFalse(empty.to_numpy().any())
        for i in range(4):
            self.add(i)
        self.add(4, source="external")
        self.add(5, verified=False)
        self.add(8)
        x, _ = impact.build_impact(self.rows(7, 9, 30), self.path)
        self.assertEqual(x.impact_covered.tolist(), [0, 1, 0])
        self.assertTrue((x.iloc[[0, 2]] == 0).all().all())
        absent = self.path.with_name("missing.sqlite")
        zeros, _ = impact.build_impact(self.rows(7), absent)
        self.assertFalse(absent.exists())
        self.assertFalse(zeros.to_numpy().any())

    def test_read_only_archive(self):
        for i in range(10):
            self.add(i)
        original = self.path.read_bytes()
        impact.build_impact(self.rows(11), self.path)
        self.assertEqual(original, self.path.read_bytes())

    def test_rounded_zero_transfer_updates_only_affiliation_after_game_day(self):
        for i in range(14):
            self.add(i, with_star=i >= 8)
        self.add(14, with_star=False)
        rows = self.rows(14, 15)
        before, _ = impact.build_impact(rows, self.path)
        original = impact._read(self.path, self.day(15))
        self.db.execute("INSERT INTO player_game_logs VALUES (?,?,?,?,?,?,?,?,?,1)",
                        (str(self.day(14)), 14, "2023-24", team_id("BOS"), "AWAY", "ATL0", 0, 0, "nba"))
        self.db.commit()
        dnp, _ = impact.build_impact(rows, self.path)
        pd.testing.assert_frame_equal(dnp, before)

        self.db.execute("UPDATE player_game_logs SET DID_NOT_PLAY=NULL WHERE DID_NOT_PLAY=1")
        self.db.commit()
        after, _ = impact.build_impact(rows, self.path)
        pd.testing.assert_series_equal(after.iloc[0], before.iloc[0])
        self.assertLess(after.impact_margin[1], before.impact_margin[1])
        changed = impact._read(self.path, self.day(15))
        np.testing.assert_array_equal(original.exposures.toarray(), changed.exposures.toarray())
        self.assertEqual(original.exposures.nnz, changed.exposures.nnz)


if __name__ == "__main__":
    unittest.main()
