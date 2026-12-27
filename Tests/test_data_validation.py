import unittest

import numpy as np
import pandas as pd

from src.Utils.Data_Validation import (
    sample_dates_by_year,
    selected_odds_tables,
    validate_games,
    validate_team_snapshot,
)


def game_frame(dataset=True):
    if dataset:
        row = {"Date": "2025-01-02", "Date.1": "2025-01-02", "TEAM_NAME": "Boston Celtics",
               "TEAM_NAME.1": "New York Knicks", "Score": 220, "OU": 219.5,
               "Home-Team-Win": 1, "OU-Cover": 1, "Days-Rest-Home": 2, "Days-Rest-Away": 1}
    else:
        row = {"Date": "2025-01-02", "Home": "Boston Celtics", "Away": "New York Knicks",
               "Points": 220, "OU": 219.5, "Win_Margin": 10, "Days_Rest_Home": 2, "Days_Rest_Away": 1}
    return pd.DataFrame([row])


def team_frame():
    return pd.DataFrame([{
        "TEAM_ID": i, "TEAM_NAME": f"Team {i}", "GP": 10, "W": 6, "L": 4, "W_PCT": .6,
        "PTS": 110, "FGM": 40, "FGA": 85, "FG3M": 10, "FG3A": 30,
        "FTM": 20, "FTA": 25, "OREB": 10, "DREB": 30, "REB": 40,
        "FG_PCT": .471, "PTS_RANK": i + 1,
    } for i in range(30)])


class TestDateSampling(unittest.TestCase):
    def test_multiple_spread_dates_in_every_year(self):
        dates = [f"{year}-{month:02d}-01" for year in range(2007, 2027) for month in range(1, 13)]
        selected = sample_dates_by_year(reversed(dates), 4)
        self.assertEqual(set(selected), {str(y) for y in range(2007, 2027)})
        for year, values in selected.items():
            self.assertEqual(values, [f"{year}-01-01", f"{year}-04-01", f"{year}-08-01", f"{year}-12-01"])

    def test_short_years_duplicates_and_invalid_dates(self):
        self.assertEqual(sample_dates_by_year(["bad", "2026-01-01", "2026-01-01", "2026-01-07"]),
                         {"2026": ["2026-01-01", "2026-01-07"]})
        self.assertEqual(sample_dates_by_year([]), {})
        with self.assertRaises(ValueError):
            sample_dates_by_year([], 1)

    def test_odds_precedence_matches_dataset_builder(self):
        self.assertEqual(selected_odds_tables(["odds_2023-24", "odds_2023-24_new", "2023-24", "2024-25"]),
                         ["odds_2023-24_new", "2024-25"])


class TestGameValidation(unittest.TestCase):
    def test_clean_dataset_and_odds(self):
        for dataset in [True, False]:
            self.assertEqual(validate_games(game_frame(dataset), "fixture", dataset), [])

    def test_snapshot_date_is_metadata_and_must_precede_game_day(self):
        frame = game_frame().assign(SnapshotDate="2025-01-01")
        self.assertEqual(validate_games(frame, "fixture", True), [])
        for value in ["2025-01-02", "2025-01-03", None, "bad"]:
            bad = frame.assign(SnapshotDate=value)
            self.assertIn("invalid_snapshot_date", {i["code"] for i in validate_games(bad, "fixture", True)})

    def test_known_corrupt_scores_and_lines_are_caught(self):
        for field, value, code in [("OU", 1955.5, "suspect_total"), ("OU", 1.5, "suspect_total"),
                                   ("OU", 220.25, "suspect_total"), ("Score", 0, "suspect_score"),
                                   ("Score", 53, "suspect_score"), ("Score", 220.5, "suspect_score")]:
            with self.subTest(field=field, value=value):
                frame = game_frame()
                frame[field] = value
                self.assertIn(code, {i["code"] for i in validate_games(frame, "fixture", True)})

    def test_under_over_and_push_labels(self):
        for score, expected in [(219, 0), (220, 2), (221, 1)]:
            with self.subTest(score=score):
                frame = game_frame()
                frame.loc[0, ["OU", "Score", "OU-Cover"]] = [220, score, expected]
                self.assertEqual(validate_games(frame, "fixture", True), [])
                frame.loc[0, "OU-Cover"] = (expected + 1) % 3
                self.assertIn("incorrect_ou_label", {i["code"] for i in validate_games(frame, "fixture", True)})

    def test_nonfinite_and_missing_features(self):
        for value in [np.nan, np.inf, -np.inf, "garbage"]:
            frame = game_frame().assign(PTS=value)
            self.assertIn("nonfinite_numeric", {i["code"] for i in validate_games(frame, "fixture", True)})

    def test_duplicate_alias_and_same_team(self):
        frame = pd.concat([game_frame(), game_frame()], ignore_index=True)
        frame.loc[:, "TEAM_NAME"] = ["Los Angeles Clippers", "LA Clippers"]
        self.assertEqual(sum(i["code"] == "duplicate_game" for i in validate_games(frame, "fixture", True)), 2)
        frame.loc[0, "TEAM_NAME.1"] = "LA Clippers"
        self.assertIn("same_team", {i["code"] for i in validate_games(frame, "fixture", True)})

    def test_dates_rest_winner_and_schema(self):
        for field, value, code in [("Date", "bad", "invalid_date"), ("Date.1", "2025-01-03", "mismatched_team_dates"),
                                   ("Days-Rest-Home", 0, "invalid_rest"), ("Days-Rest-Away", 1.5, "invalid_rest"),
                                   ("Home-Team-Win", 2, "invalid_winner")]:
            with self.subTest(field=field):
                frame = game_frame()
                frame[field] = value
                self.assertIn(code, {i["code"] for i in validate_games(frame, "fixture", True)})
        self.assertEqual(validate_games(game_frame().drop(columns="OU"), "fixture", True)[0]["code"], "missing_columns")
        self.assertEqual(validate_games(game_frame().iloc[:0], "fixture", True)[0]["code"], "empty_table")

    def test_margin_implies_valid_individual_scores(self):
        for margin in [0, 11, 221, 1.5, np.nan]:
            frame = game_frame(False)
            frame["Win_Margin"] = margin
            self.assertIn("invalid_margin", {i["code"] for i in validate_games(frame, "fixture")})


class TestTeamValidation(unittest.TestCase):
    def test_clean_snapshot_and_rounding(self):
        frame = team_frame()
        frame = frame.astype({"PTS": float, "REB": float})
        frame.loc[0, ["PTS", "REB"]] = [110.2, 40.1]
        self.assertEqual(validate_team_snapshot(frame, "fixture"), [])

    def test_corrupted_statistics(self):
        for field, value, code in [("GP", 11, "invalid_record"), ("W_PCT", .7, "incorrect_win_pct"),
                                   ("PTS", 120, "incorrect_points"), ("REB", 45, "incorrect_rebounds"),
                                   ("FGM", 90, "invalid_shooting"), ("FG_PCT", 47.1, "invalid_percentage"),
                                   ("PTS_RANK", 31, "invalid_rank"), ("PTS", np.inf, "nonfinite_stats")]:
            with self.subTest(field=field):
                frame = team_frame()
                frame[field] = value
                self.assertIn(code, {i["code"] for i in validate_team_snapshot(frame, "fixture")})

    def test_missing_duplicate_and_extra_teams(self):
        for frame in [team_frame().iloc[:-1], pd.concat([team_frame(), team_frame().iloc[:1]])]:
            self.assertIn("team_identity", {i["code"] for i in validate_team_snapshot(frame, "fixture")})
        frame = team_frame()
        frame.loc[0, "TEAM_ID"] = 1
        self.assertIn("team_identity", {i["code"] for i in validate_team_snapshot(frame, "fixture")})


if __name__ == "__main__":
    unittest.main()
