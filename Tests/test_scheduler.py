"""Offline clock-driven pilot and worker tests, with no live feeds or user jobs."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import plistlib
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts.manage_capture import activate, configuration
from src import markets
from src.forecast import EASTERN, capture, pilot, scheduler
from src.markets.normalize import stamp
from src.Players import reports, store


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.con = markets.connect(":memory:")
        self.players = store.connect(":memory:")
        self.addCleanup(self.con.close)
        self.addCleanup(self.players.close)
        scheduler.initialize(self.con)
        self.tip = datetime(2026, 12, 27, 3, 30, tzinfo=timezone.utc)
        self.day = self.tip.astimezone(EASTERN).date()
        self.start = self.tip - timedelta(hours=26)
        self.dates = {self.day + timedelta(days=n): [
            dict(home_team="MIN", away_team="OKC", date=stamp(self.tip + timedelta(days=n)))
        ] for n in range(16)}
        self.game = dict(self.dates[self.day][0], status="scheduled", home_ml=dict(a=-110, b=-115, c=-110),
                         away_ml=dict(a=-110, b=100, c=-110))

    def jobs(self, now):
        return scheduler.schedule(self.con, self.dates, now, self.start)

    def test_previous_day_dst_and_shared_tips(self):
        tip = datetime(2027, 3, 14, 19, tzinfo=EASTERN).astimezone(timezone.utc)
        day = tip.astimezone(EASTERN).date()
        rows = [dict(home_team=h, away_team=a, date=stamp(tip))
                for h, a in [("MIN", "OKC"), ("BOS", "ATL")]]
        now = tip - timedelta(hours=25)
        jobs = scheduler.schedule(self.con, {day: rows}, now, now)
        windows = [j for j in jobs if j.kind == "window"]
        self.assertEqual(len(windows), 6)
        self.assertEqual([j.deadline for j in windows], [tip - timedelta(minutes=m) for m in markets.WINDOWS])
        self.assertEqual(windows[0].deadline.astimezone(EASTERN).hour, 18)
        self.assertTrue(all(j.day == str(day) and 0 < (j.deadline - j.due).total_seconds() <= 300 for j in windows))

    def test_one_capture_per_cutoff_after_restart_and_no_late_catchup(self):
        job = next(j for j in self.jobs(self.start) if j.kind == "window")
        with patch.object(scheduler, "clock", return_value=job.due), \
                patch.object(scheduler, "execute", return_value=dict(outcome="ok")) as execute, \
                patch("builtins.print"):
            self.assertEqual(scheduler.tick(self.con, self.players, self.dates, self.start), 0)
            scheduler.initialize(self.con)
            self.assertGreater(scheduler.tick(self.con, self.players, self.dates, self.start), 0)
            execute.assert_called_once_with(self.con, self.players, job)
        self.assertNotIn(job, self.jobs(job.deadline))

    def test_tip_revision_moves_remaining_windows(self):
        moved = self.tip + timedelta(minutes=30)
        markets.ingest(self.con, self.day, [dict(self.game, date=stamp(moved))], self.start, scheduled=[])
        later = self.start + timedelta(minutes=1)
        markets.ingest(self.con, self.day, [], later, scheduled=self.dates[self.day], failed=True)
        windows = [j for j in self.jobs(later) if j.kind == "window" and j.day == str(self.day)]
        self.assertEqual(windows[-1].deadline, moved - timedelta(minutes=2))

    def test_stagger_tomorrow_with_coincident_cutoffs(self):
        self.dates[self.day + timedelta(days=1)][0]["date"] = stamp(self.tip + timedelta(hours=23, minutes=30))
        now = self.tip - timedelta(hours=1)
        jobs = [j for j in self.jobs(now) if j.kind == "window" and j.deadline == self.tip - timedelta(minutes=30)]
        self.assertEqual(len(jobs), 2)
        self.assertGreaterEqual((jobs[1].due - jobs[0].due).total_seconds(), 60)

    def test_full_window_batch_reads_both_sources_and_records_failures(self):
        job = next(j for j in self.jobs(self.start) if j.kind == "window")
        with patch.object(scheduler, "refresh_reports", return_value={"injuries": {"status": "unavailable"}}) as read, \
                patch("src.DataProviders.SbrOddsProvider.scoreboard", side_effect=RuntimeError) as odds, \
                patch("src.markets.store.schedule", return_value=self.dates[self.day]):
            result = scheduler.execute(self.con, self.players, job)
        read.assert_called_once_with(self.players, str(self.day))
        odds.assert_called_once_with(self.day)
        self.assertEqual(result["outcome"], "provider_failure")
        self.assertEqual(result["reports"]["injuries"]["status"], "unavailable")

    def test_news_uses_real_status_changes_and_reuses_the_refresh(self):
        job = next(j for j in self.jobs(self.start) if j.kind == "news")
        payload = dict(game_date=str(self.day), records=[dict(team="MIN", player_name="Player", status="Out")],
                       _artifact=dict(source_url="fixture", content=b"out", parser_version="1"))
        def refresh(con, day):
            reports.import_report(con, payload, "injuries", "fixture", job.due)
            return {"injuries": {"status": "updated"}}
        with patch.object(scheduler, "clock", return_value=job.due), \
                patch.object(scheduler, "refresh_reports", side_effect=refresh), \
                patch.object(capture, "capture", return_value=dict(request=dict(id=1, received_at=stamp(job.due),
                             outcome="ok"), decisions=[], forecast_error=None)) as run:
            self.assertEqual(scheduler.execute(self.con, self.players, job)["outcome"], "ok")
            self.assertEqual(scheduler.execute(self.con, self.players, job)["outcome"], "no_change")
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["reports"]["injuries"]["status"], "updated")

    def test_recheck_tracks_only_outstanding_paper_signals(self):
        when = self.tip - timedelta(minutes=10)
        markets.ingest(self.con, self.day, [self.game], when, scheduled=[])
        games = capture.observe(self.players, self.day, markets.replay(self.con, self.day, when), when)
        g = games[0]
        prediction = dict(g["quotes"][0], game_id=g["game_id"], tip=g["scheduled_tip_utc"],
                          home_probability=.65, model="test")
        capture.record(self.con, games, [prediction], when)
        job = next(j for j in self.jobs(when) if j.kind == "recheck")
        self.assertEqual(job.due, when + timedelta(seconds=35))
        self.assertEqual(job.deadline, when + timedelta(seconds=120))
        markets.ingest(self.con, self.day, [self.game], job.due, scheduled=[])
        updated = capture.observe(self.players, self.day, markets.replay(self.con, self.day, job.due), job.due)
        self.assertEqual(capture.record(self.con, updated, [], job.due)[0]["paper_action"], "fill")
        self.assertFalse(any(j.kind == "recheck" for j in self.jobs(job.due)))

    def test_cohort_does_not_slide_or_count_late_information(self):
        pilot.start(self.con, self.dates, self.start)
        pilot.start(self.con, {}, self.tip + timedelta(days=10))
        before = pilot.report(self.con, self.players, self.start)
        self.assertIsNone(before["target_met"])
        self.assertEqual(before["first_day"], str(self.day))
        # Twelve of fourteen qualifies. One missing date and one late price stay in the denominator.
        for i in range(13):
            tip = self.tip + timedelta(days=i)
            when = tip - timedelta(minutes=30, seconds=30 if i < 12 else -1)
            markets.ingest(self.con, self.day + timedelta(days=i), [dict(self.game, date=stamp(tip))],
                           when, scheduled=[])
        final = pilot.report(self.con, self.players, self.tip + timedelta(days=20))
        self.assertTrue(final["target_met"])
        self.assertEqual(final["completed_slates"], 14)
        self.assertEqual(final["three_books_30m"], 12)
        self.assertEqual(final["scheduled_games"], 14)
        self.assertEqual(final["windows"][30]["observed"], 12)
        self.assertEqual(final["windows"][30]["attempted"], 12)
        self.assertEqual(final["slates"][0]["books_30m"], dict(a=1, b=1, c=1))
        self.assertEqual(final["slates"][-1]["missing_30m"][0]["reason"], "no_observation")
        self.assertEqual(final["windows"][30]["both_lineups"], 0)

    def test_start_excludes_partial_slate_and_keeps_missed_24h_windows(self):
        now = self.tip - timedelta(minutes=15)
        pilot.start(self.con, self.dates, now)
        status = pilot.report(self.con, self.players, now)
        self.assertEqual(status["first_day"], str(self.day + timedelta(days=1)))
        self.assertIsNone(status["fraction_30m"])
        self.assertFalse(pilot.report(self.con, self.players, now + timedelta(days=16))["target_met"])

    def test_before_start_window_stays_in_the_denominator(self):
        now = self.tip - timedelta(hours=4)
        pilot.start(self.con, self.dates, now)
        status = pilot.report(self.con, self.players, now)
        self.assertEqual(status["windows"][1440]["before_start"], 1)
        self.assertEqual(status["windows"][360]["before_start"], 1)
        self.assertEqual(status["windows"][30]["due"], 0)

    def test_launch_agent_uses_project_environment_and_atomic_report(self):
        config = configuration(Path("/project folder"), "/project folder/env/bin/python", "worker.log")
        plist = plistlib.loads(plistlib.dumps(config))
        self.assertEqual(plist["ProgramArguments"][-2:], ["src.forecast.scheduler", "run"])
        self.assertTrue(plist["RunAtLoad"])
        with TemporaryDirectory() as root:
            path = Path(root) / "output" / "report.json"
            scheduler.write_report(path, {"slates": []})
            self.assertEqual(json.loads(path.read_text()), {"slates": []})
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_reload_preserves_existing_agent_and_retries_transient_bootstrap(self):
        with patch("scripts.manage_capture.subprocess.run") as command, patch("scripts.manage_capture.time.sleep"):
            activate("domain", "service", "path", True, True)
            command.assert_called_once_with(["launchctl", "kickstart", "-k", "service"], check=True)
            command.reset_mock()
            command.side_effect = [Mock(returncode=0), Mock(returncode=5), Mock(returncode=0)]
            activate("domain", "service", "path", True, False)
            self.assertEqual([c.args[0][1] for c in command.call_args_list], ["bootout", "bootstrap", "bootstrap"])
