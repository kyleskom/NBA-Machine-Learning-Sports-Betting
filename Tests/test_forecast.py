from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.Utils.Expected_Value import edge, no_vig
from src.Utils.rest import recent_games
from src.forecast import BUNDLE, EASTERN, ROOT, live, paper
from src.forecast.features import build
from src.forecast.model import fit, predict
from src.forecast.train import signal, simulate, split


class TestForecast(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 25, 23, tzinfo=timezone.utc)
        self.game = dict(date="2026-12-26T01:00Z", home_team="Minnesota Timberwolves",
                         away_team="Oklahoma City Thunder", status="Scheduled",
                         home_ml={"book": -125}, away_ml={"book": 110}, total={"book": 220.5})

    def quotes(self, **kwargs):
        return live.quotes([dict(self.game, **kwargs)], ["book"], self.now, [])["book"]

    def test_no_vig_and_bet_boundary(self):
        self.assertAlmostEqual(no_vig(-110, -110), .5)
        self.assertLess(edge(.5, -110), 0)
        self.assertEqual(signal(.5, -110, -110), "pass")
        self.assertEqual(signal(.3, -110, -110), "away")
        for h, a in [(0, -110), (100, np.inf), (-500, -500), (300, 300)]:
            with self.assertRaises(ValueError):
                no_vig(h, a)

    def test_eastern_tip_and_live_filter(self):
        self.assertEqual(len(self.quotes()), 1)
        for change in [dict(status="Final"), dict(home_score=2), dict(status="postponed"),
                       dict(date="2026-12-26T11:00Z"), dict(date=self.now.isoformat()),
                       dict(date="2026-12-26T01:00")]:
            self.assertEqual(self.quotes(**change), [])
        with self.assertRaises(RuntimeError):
            self.quotes(away_ml={})
        with self.assertRaises(ValueError):
            live.quotes([self.game, self.game], ["book"], self.now, [])

    def test_spread_only_from_valid_paired_book(self):
        spread = dict(home_spread={"book": -2.5}, away_spread={"book": 2.5},
                      home_spread_odds={"book": -110}, away_spread_odds={"book": -110})
        self.assertEqual(self.quotes(**spread)[0]["home_handicap"], -2.5)
        self.assertIsNone(self.quotes(**spread, market_status={"spread": {"book": "suspended"}})[0]["home_handicap"])
        spread["away_spread_odds"] = {"elsewhere": -110}
        self.assertIsNone(self.quotes(**spread)[0]["home_handicap"])

    def test_rest_detects_unpriced_game_ignores_target_day(self):
        with sqlite3.connect(":memory:") as con:
            dates = set()
            for day, gp in [(22, 8), (23, 9), (24, 9), (25, 10)]:
                name = f"2026-12-{day}"
                dates.add(name)
                con.execute(f'CREATE TABLE "{name}" AS SELECT "Boston Celtics" TEAM_NAME, ? GP', (gp,))
            self.assertEqual(recent_games(con, date(2026, 12, 25), dates, date(2026, 10, 20)),
                             {"Boston Celtics": 2})

    def test_rest_uses_downloaded_snapshot_and_skips_impossible_finals(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "history.sqlite"
            with sqlite3.connect(db) as con:
                con.execute('CREATE TABLE "2026-12-23" AS SELECT "Boston Celtics" TEAM_NAME, 20 GP')
                con.execute('CREATE TABLE "2026-27" AS SELECT "2026-12-24" Date, "Miami Heat" Home, '
                            '"Orlando Magic" Away, 210 Points, 3 Win_Margin')
            teams = {"Boston Celtics": {"GP": 21}, "Miami Heat": {"GP": 19}}
            with patch.object(live.stats, "DB_PATH", db), patch.object(live, "ODDS", db):
                rest = live.rest_days(date(2026, 12, 25), teams)
            self.assertEqual(rest, {"Boston Celtics": 1, "Miami Heat": 7})

    def test_reversed_schedule_and_conflicting_matchups_are_not_priced(self):
        home, away = self.game["home_team"], self.game["away_team"]
        tip = datetime.fromisoformat(self.game["date"])
        with self.assertRaises(RuntimeError):
            live.quotes([self.game], ["book"], self.now, [(away, home, tip)])
        with self.assertRaises(ValueError):
            live.quotes([self.game, dict(self.game, away_team="Miami Heat")], ["book"], self.now, [])

    def test_price_cannot_expire_during_model_refresh(self):
        quote = self.quotes(provider_time={"book": (self.now - timedelta(seconds=299)).isoformat()})
        with patch.object(live, "datetime", wraps=datetime) as clock, \
                patch.object(live, "board", return_value={"book": quote}), \
                patch.object(live, "forecast", return_value=quote):
            clock.now.side_effect = [self.now, self.now + timedelta(seconds=2)]
            with self.assertRaises(RuntimeError):
                live.predict_today("book")

    def test_only_expired_book_drops_out_during_inference(self):
        stale, = self.quotes(provider_time={"book": (self.now - timedelta(seconds=299)).isoformat()})
        current = dict(stale, book="other", provider_time=None)
        with patch.object(live, "datetime", wraps=datetime) as clock, \
                patch.object(live, "board", return_value={"book": [stale], "other": [current]}), \
                patch.object(live, "forecast", return_value=[stale, current]):
            clock.now.side_effect = [self.now, self.now + timedelta(seconds=2)]
            self.assertEqual(live.predict_all(["book", "other"]), {"other": [current]})

    def test_manual_prompts_leave_stdout_for_json(self):
        stdout, stderr = StringIO(), StringIO()
        schedule = [(self.game["home_team"], self.game["away_team"], self.now + timedelta(hours=2))]
        with patch.object(live, "datetime", wraps=datetime) as clock, \
                patch.object(live, "schedule", return_value=schedule), \
                patch("sys.stdin", StringIO("-125\n110\n220.5\n")), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            clock.now.return_value = self.now
            rows = live.board(["manual"], self.now)
            print(json.dumps(rows))
        self.assertEqual(json.loads(stdout.getvalue())["manual"][0]["total"], 220.5)
        self.assertIn("moneyline", stderr.getvalue())

    def test_manual_entry_does_not_retimestamp_the_first_game(self):
        schedule = [("Minnesota Timberwolves", "Oklahoma City Thunder", self.now + timedelta(hours=2)),
                    ("Boston Celtics", "Miami Heat", self.now + timedelta(hours=3))]
        later = self.now + timedelta(seconds=121)
        with patch.object(live, "datetime", wraps=datetime) as clock, \
                patch.object(live, "schedule", return_value=schedule), \
                patch("sys.stdin", StringIO("-125\n110\n220.5\n-115\n105\n\n")), redirect_stderr(StringIO()):
            clock.now.side_effect = [self.now, self.now, later, later, later]
            rows = live.board(["manual"], self.now)["manual"]
        self.assertEqual([row["home"] for row in rows], ["Boston Celtics"])
        self.assertEqual(rows[0]["observed"], later.isoformat())

    def test_incomplete_team_snapshot_fails_before_model_lookup(self):
        with patch.object(live, "prior_teams", return_value={"Boston Celtics": {"GP": 20}}):
            with self.assertRaisesRegex(ValueError, "Incomplete prior team statistics"):
                live.match_frame(self.quotes(), self.now.date())

    def test_live_market_eligibility(self):
        for change in [dict(market_status={"moneyline": {"book": "suspended"}}),
                       dict(provider_time={"book": "2026-12-25T22:54:59Z"}),
                       dict(provider_time="2026-12-25T23:00:01Z"), dict(provider_time="invalid"),
                       dict(home_ml={"book": -125, "BOOK": -124})]:
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.quotes(**change)
        self.assertEqual(self.quotes(status=""), [])
        row = self.quotes(home_score="0", provider_time="2026-12-25T22:55:00Z",
                          market_status={"total": {"book": "suspended"}})[0]
        self.assertIsNone(row["total"])

    def test_bundle_roundtrip_missing_line_and_no_outcome_dependency(self):
        day = date(2026, 12, 25)
        bundle = json.loads(BUNDLE.read_text())
        rows = self.quotes() + self.quotes(total={})
        outputs = live.forecast(rows, day, bundle)
        self.assertIsNone(outputs[1]["over_probability"])
        self.assertAlmostEqual(outputs[0]["home_probability"], outputs[1]["home_probability"])
        self.assertEqual(outputs[0]["decision"], "PASS")
        frame = live.match_frame(rows[:1], day)
        x = build(frame)
        changed = frame.assign(Score=500, Win_Margin=120)
        pd.testing.assert_frame_equal(x, build(changed[changed.columns[::-1]]))
        with self.assertRaises(ValueError):
            live.forecast(rows, day, dict(bundle, through=day.isoformat()))
        with self.assertRaises(ValueError):
            predict(x, dict(bundle["moneyline"], columns=["Score"]))

    def test_train_and_replay_same_snapshot(self):
        with sqlite3.connect((ROOT / "Data/dataset.sqlite").as_uri() + "?mode=ro", uri=True) as con:
            frame = pd.read_sql_query('SELECT * FROM dataset_pregame WHERE Date="2026-12-23"', con)
        self.assertGreater(len(frame), 0)
        rows = [dict(home=h, away=a, fair=.57, total=line) for h, a, line in
                zip(frame.TEAM_NAME, frame["TEAM_NAME.1"], frame.OU)]
        x = build(frame.assign(fair=.57))
        replay = build(live.match_frame(rows, date(2026, 12, 23)))
        pd.testing.assert_frame_equal(x, replay, check_dtype=False)
        y = frame["Home-Team-Win"]
        model = fit(x, y, "moneyline", 20)
        np.testing.assert_allclose(predict(x, model), predict(replay, json.loads(json.dumps(model))))

    def test_fold_cutoff_and_settlement(self):
        rows = pd.DataFrame({"Date": ["2025-06-01", "2025-10-21", "2025-10-21"],
                             "ML_Home": [-110] * 3, "ML_Away": [100] * 3,
                             "Home-Team-Win": [1, 1, 0]})
        past, future = split(rows, 2025)
        self.assertEqual(rows.Date[past].max(), "2025-06-01")
        result, sides, _ = simulate(rows[future], [.1, .1])
        self.assertEqual(sides, ["away", "away"])
        self.assertEqual((result["bets"], result["max_drawdown"], result["units"]), (2, 1, 0))

    def test_paper_observation_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.sqlite"
            odds = Path(directory) / "odds.sqlite"
            now = datetime.now(timezone.utc)
            tip = now + timedelta(hours=1)
            row = dict(home="A", away="B", book="test", model="fixture", total=None,
                       over_probability=None, tip=tip.isoformat(), observed=now.isoformat(),
                       home_probability=.7, home_odds=140, away_odds=-155, paper_side="home")
            self.assertEqual(paper.record([row], path), 1)
            self.assertEqual(paper.record([dict(row, home_odds=250)], path), 0)
            self.assertEqual(paper.record([dict(row, book=" TEST ", home_odds=250)], path), 0)
            with self.assertRaises(ValueError):
                paper.record([dict(row, provider_time=(now - timedelta(minutes=6)).isoformat())], path)
            with self.assertRaises(ValueError):
                paper.record([dict(row, tip=now.isoformat())], path)
            with sqlite3.connect(odds) as con:
                con.execute('CREATE TABLE "2026-27" AS SELECT ? Date, "A" Home, "B" Away, '
                            '210 Points, 10 Win_Margin', (tip.astimezone(EASTERN).date().isoformat(),))
            self.assertEqual(paper.settle(path, odds), (0, 0))
            with patch.object(paper, "datetime", wraps=datetime) as clock:
                clock.now.return_value = tip + timedelta(hours=3)
                with sqlite3.connect(odds) as con:
                    con.execute('UPDATE "2026-27" SET Win_Margin=3')
                self.assertEqual(paper.settle(path, odds), (0, 0))
                with sqlite3.connect(odds) as con:
                    con.execute('UPDATE "2026-27" SET Win_Margin=10')
                for _ in range(2):
                    self.assertEqual(paper.settle(path, odds), (1, 1.4))
