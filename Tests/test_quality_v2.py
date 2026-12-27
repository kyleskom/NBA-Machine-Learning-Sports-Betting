"""The frozen audit and gate fixtures require only the tracked public databases."""
import json
import unittest

import pandas as pd

from src.forecast import ROOT, quality_v2, train
from src.forecast.calendar_v2 import Calendar, Final, Gap
from src.Players.identity import team_id
from src.Utils.Data_Validation import audit_databases


class QualityGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = audit_databases(ROOT / "Data")
        cls.original, _ = train.historical(ROOT / "Data")
        keys = [("2012-11-03", "Chicago Bulls", "New Orleans Pelicans"),
                ("2012-11-04", "Toronto Raptors", "Minnesota Timberwolves"),
                ("2022-06-13", "Golden State Warriors", "Boston Celtics"),
                ("2024-04-28", "Indiana Pacers", "Milwaukee Bucks")]
        sample = cls.original.set_index(train.KEY).loc[keys].reset_index()
        cls.rows = sample.assign(
            FinalID=["nba:0021200031", "nba:0021200038", "nba:0042100405", "nba:0042300124"],
            HomePrevious=["2012-11-02", "2012-11-03", "2022-06-10", "2024-04-26"],
            AwayPrevious=["2012-11-02", "2012-11-02", "2022-06-10", "2024-04-26"],
            HomePoints=((sample.Score + sample.Win_Margin) / 2).astype(int),
            AwayPoints=((sample.Score - sample.Win_Margin) / 2).astype(int), snapshot_status="verified")
        for side in ("Home", "Away"):
            prior = pd.to_datetime(cls.rows[side + "Previous"])
            cls.rows["Days-Rest-" + side] = (pd.to_datetime(sample.Date) - prior).dt.days
        games = [Final(r.FinalID, r.Date, team_id(r.Home), team_id(r.Away),
                       r.HomePoints, r.AwayPoints, "", "") for r in cls.rows.itertuples()]
        # Fixture dates come from the tracked schedule. Prior scores are irrelevant here.
        schedule = pd.read_csv(ROOT / "Data/nba-history-UTC.csv")
        prior_ids = ["nba:00212000" + n for n in ("19", "21", "23", "29")] + ["nba:0042100404", "nba:0042300123"]
        games += [Final(r.game_id, r.Date, team_id(r.Home), team_id(r.Away), 100, 90, "", "")
                  for r in schedule[schedule.game_id.isin(prior_ids)].itertuples()]
        cls.calendar = Calendar(games)

    def gate(self, rows, *, original=None, calendar=None, audit=None):
        return quality_v2.quality_gate(ROOT, self.original if original is None else original, rows,
                                       calendar=calendar or self.calendar, audit=audit or self.audit)

    def test_frozen_public_audit_fully_accounted(self):
        report = self.gate(self.rows)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["legacy_status"], "failed")
        self.assertEqual(report["candidate_games"], 4)
        self.assertEqual(len(report["dispositions"]), 599)
        for original, row in zip(self.audit["issues"], report["dispositions"], strict=True):
            self.assertEqual(original, {k: row[k] for k in original})
            self.assertIn(row["action"], {"quarantined", "excluded", "resolved"})
            self.assertTrue(row["reason"])
            if row["code"] == "suspect_total":
                self.assertEqual(row["action"], "quarantined")
        self.assertEqual(report["disposition_counts"]["quarantined"], 82)
        self.assertEqual(report["snapshots"]["2012-11-02"], dict(teams=23, games_checked=1))
        self.assertEqual(report["snapshots"]["2007-10-30"], dict(teams=6, games_checked=0))
        mismatch = next(d for d in report["dispositions"]
                        if d["code"] == "source_mismatch" and d["home"] == "Indiana Pacers")
        self.assertEqual((mismatch["action"], mismatch["score"]), ("resolved", 239))
        self.assertEqual(self.rows.ML_Away.iloc[2], "+145\xa0")

    def test_issue_drift_rejected_even_if_counts_match(self):
        changed = list(self.audit["issues"])
        changed[0] = dict(changed[0], detail="revised")
        with self.assertRaisesRegex(ValueError, "Legacy audit changed"):
            self.gate(self.rows, audit=dict(self.audit, issues=changed))

    def test_bad_keys_evidence_labels_rest_and_price_drift_fail_closed(self):
        for field, value in [("Date", "2012-11-01"), ("FinalID", self.rows.FinalID.iloc[1]),
                             ("snapshot_status", "unknown"), ("HomePrevious", self.rows.Date.iloc[0]),
                             ("AwayPrevious", "2012-11-04"), ("Days-Rest-Away", 2),
                             ("HomePoints", 0), ("Points", 241), ("FinalID", "unknown"),
                             ("OU-Cover", -1), ("ML_Home", -2000), ("OU", 210.5)]:
            changed = self.rows.copy()
            changed.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.gate(changed)

    def test_missing_appearance_and_intervening_gap_fail_closed(self):
        gap = Gap("2022-06-11", (team_id("BOS"),), "unresolved", "unknown participation")
        for cal in [Calendar(self.calendar.games, gaps=[gap]),
                    Calendar(g for g in self.calendar.games if g.day != "2022-06-10")]:
            with self.assertRaisesRegex(ValueError, "previous game"):
                self.gate(self.rows, calendar=cal)

    def test_flagged_snapshots_are_rechecked_against_team_database(self):
        changed = self.rows.copy()
        changed.loc[0, "GP.1"] += 1
        with self.assertRaisesRegex(ValueError, "altered Away team snapshot"):
            self.gate(changed, original=changed[self.original.columns])
