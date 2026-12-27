"""Chronological market comparisons, possession simulation and archival schedules."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts import backfill_schedule, market_heatmap
from src.Players.archive import schedule
from src.Players.identity import team_id
from src.forecast import player_models, research, simulation, trees


def squad():
    return pd.DataFrame(dict(play_probability=[1.] * 8 + [0.], baseline=[30.] * 8 + [0.],
                             conditional_minutes=30., conditional_sd=5., minute_cap=40.,
                             creation=.7, perimeter=.15))


class Simulations(unittest.TestCase):
    def test_caps_outs_and_incomplete_depth(self):
        players = squad()
        minutes = simulation.rotations(players, np.random.default_rng(4), 200)
        np.testing.assert_allclose(minutes.sum(axis=1), 240.)
        self.assertTrue((minutes[:, -1] == 0.).all())
        self.assertLessEqual(minutes.max(), 40.)
        minutes = simulation.rotations(players.iloc[:4], np.random.default_rng(4), 200)
        np.testing.assert_allclose(minutes.sum(axis=1), 160.)

    def test_reproducible_distributions_and_higher_efficiency(self):
        args = ("same game", (120, 108, 98), squad(), squad())
        first, total = simulation.simulate(*args)
        repeat, repeated_total = simulation.simulate(*args)
        self.assertEqual(first, repeat)
        np.testing.assert_array_equal(total, repeated_total)
        self.assertTrue(.65 < first["sim_home"] < .90)
        self.assertTrue(0 < first["sim_overtime"] < .1)
        self.assertTrue(9 < first["sim_margin"] < 15)
        self.assertAlmostEqual(first["sim_points"], total.mean())
        with self.assertRaises(ValueError):
            simulation.simulate("missing", (0, 0, 0), squad(), squad())

    def test_market_cannot_move_score_simulation(self):
        rows = pd.DataFrame(dict(Date=["2025-11-01"], Home="ATL", Away="BOS", OU=210.5), index=[3])
        players = pd.concat([squad().assign(Date="2025-11-01", team=team_id(t)) for t in ("ATL", "BOS")])
        with patch.object(simulation, "build_possessions", return_value=(pd.DataFrame([[110, 110, 98]]), {})):
            low = simulation.build(rows, players)
            high = simulation.build(rows.assign(OU=240.5, fair=.95, Score=300), players)
        cols = simulation.SIDE + simulation.TOTAL
        pd.testing.assert_frame_equal(low[cols], high[cols])
        self.assertGreater(low.at[3, "sim_over"], high.at[3, "sim_over"])


class MarketResearch(unittest.TestCase):
    def test_bundled_snapshot_has_distinct_inputs_and_targets(self):
        rows, x = research.frozen()
        self.assertGreater(len(rows), 5000)
        self.assertFalse(set(x).intersection(research.CONTEXT + research.intelligence.CLOSING))
        for task in ("moneyline", "total"):
            needed = player_models.columns(task)["impact"] + sum(research.groups(task).values(), [])
            self.assertFalse(set(needed) - set(x))


    def test_odds_blind_model_and_market_error_offset(self):
        rows = pd.DataFrame({"Date": [f"{year}-11-0{i}" for year in range(2023, 2026) for i in (1, 2)],
                             "Home-Team-Win": [0, 1] * 3, "fair": .72})
        columns = player_models.columns("moneyline")["impact"] + sum(research.groups("moneyline").values(), [])
        x = pd.DataFrame(0., index=rows.index, columns=columns)
        x["market"], x["sim_home"], x["consensus_books"] = logit(.72), .55, range(6)
        x["close_probability"] = .987
        seen = []

        def predict(a, y, b, train_base, test_base, settings, regression):
            self.assertFalse((b == .987).any())
            if regression:
                np.testing.assert_allclose(train_base, .72)
                return test_base
            seen.append(b)
            return expit(test_base)

        with patch.object(trees, "predict_variant", side_effect=predict):
            variants = research.forecasts(rows, x, "moneyline", "xgb", [2025])
            label, (_, members) = next(variants)
            self.assertEqual(label, "Independent")
            self.assertTrue(all(np.isin(b, [0., .55]).all() for b in seen))
            np.testing.assert_allclose(members, .55)
            fits = dict(variants)
        self.assertIn("Quotes", fits)
        self.assertNotIn("Lineups", fits)
        self.assertNotIn("Market error without lineups", fits)
        np.testing.assert_allclose(fits["Market error"][1], .72)
        # Both fits must use the same market offset and training windows.
        x["lineup_net"] = np.arange(len(x)) + 100
        widths = []

        def control(a, y, b, train_base, test_base, settings, regression):
            if regression:
                np.testing.assert_allclose(train_base, .72)
                widths.append((a.shape[1], bool((a >= 100).any())))
            return predict(a, y, b, train_base, test_base, settings, regression)

        with patch.object(trees, "predict_variant", side_effect=control):
            fits = dict(research.forecasts(rows, x, "moneyline", "xgb", [2025]))
        self.assertIn("Market error without lineups", fits)
        self.assertEqual(set(widths), {(widths[0][0], False), (widths[0][0] + 1, True)})

    def test_heatmap_requires_paired_games(self):
        data = pd.DataFrame(dict(task="moneyline", family=["control", "xgb", "xgb"],
                                 features=["Market", "Previous", "Combined"], probability=[.52, .54, .6],
                                 Date="2025-11-01", Home="ATL", Away="BOS", actual=1))
        result = pd.DataFrame(market_heatmap.effects(data, "moneyline"))
        self.assertTrue((result.benefit > 0).all())
        self.assertIn("xgb / Combined", market_heatmap.render(result))
        data.loc[0, "actual"] = 0
        with self.assertRaisesRegex(ValueError, "identical outcomes"):
            list(market_heatmap.effects(data, "moneyline"))

    def test_only_exact_schedule_keys_replace_obsolete_matchups(self):
        game = dict(gameStatus=3, gameId="1", homeTeam={"teamId": team_id("ATL")},
                    awayTeam={"teamId": team_id("BOS")}, gameDateTimeUTC="2021-12-02T01:00:00Z")
        doc = {"leagueSchedule": dict(seasonYear="2021-22", leagueId="00", gameDates=[dict(games=[game])])}
        def matches(day):
            keys = {"nba:1": (day, team_id("ATL"), team_id("BOS"))}
            return list(backfill_schedule.matched(doc, "2021-22", keys))
        self.assertFalse(matches("2021-12-02"))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "nba-2021-UTC.csv").write_text("Date,Home Team,Away Team\n02/12/2021 01:00,ATL,CLE\n")
            pd.DataFrame(matches("2021-12-01")).to_csv(root / "nba-history-UTC.csv", index=False)
            self.assertEqual(schedule(root).Away.tolist(), ["Boston Celtics"])
            self.assertEqual(schedule(root, include_history=False).Away.tolist(), ["CLE"])
