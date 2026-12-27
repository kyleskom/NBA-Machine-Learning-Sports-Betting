import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from src import markets
from src.Players import store, reports
from src.forecast import capture


class SlateTest(unittest.TestCase):
    def setUp(self):
        self.con = markets.connect(":memory:")
        self.players = store.connect(":memory:")
        self.addCleanup(self.con.close)
        self.addCleanup(self.players.close)
        capture.initialize(self.con)
        self.now = datetime(2026, 12, 25, 23, 30, tzinfo=timezone.utc)
        self.tip = self.now + timedelta(minutes=30)
        self.day = self.now.date()
        self.game = dict(home_team="MIN", away_team="OKC", date=self.tip.isoformat(),
                         status="scheduled", home_ml={"a": -110, "b": -120}, away_ml={"a": -110, "b": 105})

    def games(self, now, **updates):
        markets.ingest(self.con, self.day, [dict(self.game, **updates)], now, scheduled=[])
        return capture.observe(self.players, self.day, markets.replay(self.con, self.day, now), now)

    def step(self, seconds, p=.6, **updates):
        now = self.now + timedelta(seconds=seconds)
        games = self.games(now, **updates)
        predictions = [dict(q, game_id=g["game_id"], tip=g["scheduled_tip_utc"],
                            home_probability=p, model="test") for g in games for q in g["quotes"]]
        return capture.record(self.con, games, predictions, now)

    def test_signal_dedup_delay_fill_and_final(self):
        first = self.step(0)[0]
        self.assertEqual(first["real_money"], "PASS")
        self.assertEqual(first["paper_action"], "signal")
        self.assertEqual(first["selected"]["book"], "a")
        self.assertEqual(self.step(0), [])
        self.assertIsNone(self.step(29)[0]["ticket_event"])
        self.assertEqual(self.step(30, home_ml={"a": 100})[0]["ticket_event"][0], "fill")
        self.assertIsNone(self.step(40)[0]["ticket_event"])
        last = self.step(9000, status="final", home_score=110, away_score=90)[0]
        self.assertEqual(last["ticket_event"], ("closed", dict(status="final", units=1.)))
        self.assertEqual(self.con.execute("SELECT count(*) FROM ticket_events").fetchone()[0], 3)
        original = json.loads(self.con.execute("SELECT evidence FROM decisions ORDER BY decided_at").fetchone()[0])
        self.assertEqual(len(original["game"]["quotes"]), 2)
        self.assertEqual(original["game"]["availability"]["home"]["injuries"]["status"], "UNKNOWN")

    def test_void_on_worse_price_even_when_another_book_improves(self):
        self.step(0)
        action = self.step(45, home_ml={"a": -115, "b": 100})[0]["ticket_event"]
        self.assertEqual(action[1]["reason"], "worse_price")
        self.assertIsNone(self.step(75)[0]["ticket_event"])

    def test_cannot_skip_an_unfavorable_recheck(self):
        self.step(0)
        self.games(self.now + timedelta(seconds=32), status="suspended")
        self.assertEqual(self.step(40)[0]["ticket_event"][1]["reason"], "missed_recheck")

    def test_reschedule_void(self):
        self.step(0)
        action = self.step(50, date=(self.tip + timedelta(hours=1)).isoformat())[0]["ticket_event"]
        self.assertEqual(action[1]["reason"], "schedule_change")

    def test_missing_recheck_cannot_become_a_win(self):
        self.step(0)
        action = self.step(121)[0]["ticket_event"]
        self.assertEqual(action[1]["reason"], "expired")

    def test_late_news_and_suspension_cannot_rewrite_earlier_decision(self):
        self.step(0)
        later = self.now + timedelta(seconds=45)
        payload = dict(game_date=str(self.day), published_at=self.now - timedelta(minutes=1),
                       records=[dict(team="MIN", player_name="Test", status="out")],
                       _artifact=dict(source_url="fixture", content=b"out", parser_version="1"))
        reports.import_report(self.players, payload, "injuries", "fixture", later)
        self.assertEqual(self.step(45, status="suspended")[0]["ticket_event"][1]["status"], "void")
        for when, n in [(later, 1), (self.now, 0)]:
            games = markets.replay(self.con, self.day, when)
            result = capture.observe(self.players, self.day, games, when)[0]
            self.assertEqual(len(result["availability"]["home"]["injuries"]["records"]), n)
            self.assertEqual(len(result["quotes"]), 0 if n else 2)

    def test_old_prediction_does_not_price_new_response(self):
        game = self.games(self.now)[0]
        pred = dict(game["quotes"][0], game_id=game["game_id"], tip=game["scheduled_tip_utc"],
                    home_probability=.9, model="test")
        updated = self.games(self.now + timedelta(seconds=1))[0]
        self.assertIsNone(capture.select_price(updated, [pred]))

    def test_cli_replay_never_refreshes(self):
        with patch("sys.argv", ["capture", "--as-of", self.now.isoformat(), "--day", str(self.day),
                                "--players-db", ":memory:", "--markets-db", ":memory:"]), \
                patch("builtins.print"), patch.object(capture, "refresh_reports") as refresh, \
                patch.object(markets, "collect") as collect:
            capture.main()
        refresh.assert_not_called()
        collect.assert_not_called()
