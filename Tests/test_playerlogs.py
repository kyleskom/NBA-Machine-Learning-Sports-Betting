"""Offline NBA player/team response, reconciliation and as-of history checks."""

from datetime import datetime
import json
import unittest
from unittest.mock import patch

from src.Players import ingest
from src.Players.http import FeedError
from src.Players.store import NUMERIC, connect

RECEIVED = '2025-10-22T11:00:00+00:00'
TIP = '2025-10-23T00:00:00Z'  # October 22 Eastern


def game(game_id='0022500001', overtime=0):
    players, teams = [], []
    for i, (tid, matchup, wl) in enumerate([
        (1610612738, 'BOS vs. ATL', 'W'),
        (1610612737, 'ATL @ BOS', 'L'),
    ]):
        common = dict(GAME_ID=game_id, TEAM_ID=tid, MATCHUP=matchup, WL=wl,
                      GAME_DATE='2025-10-21', SEASON_ID='22025')
        stats = dict.fromkeys(NUMERIC, 0)
        stats.update(MIN=48 + overtime * 5, FGM=10 - i, FGA=22, PTS=20 - 2 * i,
                     PLUS_MINUS=10 - 20 * i)
        teams.append({**common, **{k: v * 5 for k, v in stats.items()}})
        for j in range(5):
            pid = 10 * i + j + 1
            players.append(dict(common, **stats, PLAYER_ID=pid, PLAYER_NAME=f'Player {pid}'))
    return players, teams


def response(rows):
    headers = list(dict.fromkeys(key for row in rows for key in row))
    return {'resultSets': [{'headers': headers, 'rowSet': [
        [row.get(k) for k in headers] for row in rows
    ]}]}


class PlayerLogs(unittest.TestCase):
    def setUp(self):
        self.con = connect(':memory:')
        self.addCleanup(self.con.close)

    def ingest(self, players, teams, received=RECEIVED):
        with patch.object(ingest, 'get_json', side_effect=[response(players), response(teams)]) as get, \
                patch.object(ingest, 'datetime') as clock:
            clock.now.return_value = datetime.fromisoformat(received)
            result = ingest.ingest_season(self.con, '2025-26')
            self.assertEqual([c.kwargs['params']['PlayerOrTeam'] for c in get.call_args_list],
                             ['P', 'T'])
            self.assertTrue(all(c.args[0] == ingest.NBA_URL for c in get.call_args_list))
            return result

    def test_overtime_zero_minutes_unknown_status_and_independent_sides(self):
        players, teams = game(overtime=2)
        players.append(dict(players[0], **dict.fromkeys(NUMERIC, 0), PLAYER_ID=99))
        players[1]['MIN'] -= 1  # whole-minute source rounding
        summary = self.ingest(players, teams)
        self.assertEqual(summary['new_player_games'], 11)
        self.assertEqual(summary['unknown_starts'], 11)
        self.assertEqual(summary['unknown_dnp'], 11)
        frame = ingest.history_before(self.con, '2025-10-22', '2025-10-22T08:00:00-04:00', TIP)
        self.assertEqual(set(frame.OVERTIMES), {2})
        zero = frame[frame.PLAYER_ID == 'nba:99'].iloc[0]
        self.assertEqual(zero.MIN, 0)
        self.assertEqual(json.loads(zero.RAW_JSON)['PLAYER_ID'], 99)
        self.assertIsNone(zero.DID_NOT_PLAY)
        self.assertIsNone(zero.STARTER)
        self.assertIsNone(zero.DNP_REASON)
        self.assertEqual(zero.HOME_AWAY, 'HOME')
        self.assertEqual(zero.OPPONENT_TEAM_ID, 1610612737)

    def test_bad_rotation_or_identity_quarantines_whole_game_only(self):
        good_players, good_teams = game()
        for name, damage in {
            'duplicate': lambda p, t: p.append(p[0]),
            'unmatched': lambda p, t: p[0].update(TEAM_ID=12345),
            'wrong season': lambda p, t: p[1].update(SEASON_ID='22024'),
            'two away': lambda p, t: t[0].update(MATCHUP='BOS @ ATL'),
            'missing team': lambda p, t: t.pop(),
            'missing minutes': lambda p, t: p[0].update(MIN=None),
            'short minutes': lambda p, t: p[0].update(MIN=40),
            'wrong overtime': lambda p, t: t[1].update(MIN=265),
            'points': lambda p, t: t[0].update(PTS=111),
            'impossible attempts': lambda p, t: p[2].update(FGA=1),
            'partial starters': lambda p, t: p[1].update(STARTER=1),
            'missing player': lambda p, t: p[0].update(PLAYER_ID=None),
            'DNP played': lambda p, t: p[0].update(DID_NOT_PLAY=1),
        }.items():
            with self.subTest(name=name):
                players, teams = game('0022500002')
                damage(players, teams)
                result = self.ingest(players + good_players, teams + good_teams)
                self.assertEqual(result['quarantined'], 1)
                self.assertEqual(self.con.execute(
                    'SELECT DISTINCT GAME_ID FROM player_game_logs').fetchall(), [('nba:0022500001',)])

    def test_explicit_starters_and_dnp(self):
        players, teams = game()
        for player in players:
            player.update(STARTER=1, DID_NOT_PLAY=0, DNP_REASON=None)
        players.append(dict(players[0], **dict.fromkeys(NUMERIC, 0), PLAYER_ID=99,
                            STARTER=0, DID_NOT_PLAY=1, DNP_REASON='Coach decision'))
        players[1]['STARTER'] = 0
        self.assertEqual(self.ingest(players, teams)['quarantined'], 1)
        players[1]['STARTER'] = 1
        self.assertEqual(self.ingest(players, teams)['new_player_games'], 11)
        self.assertEqual(self.con.execute(
            'SELECT DNP_REASON FROM player_game_logs WHERE DID_NOT_PLAY=1').fetchone(),
            ('Coach decision',))

    def test_unfinished_game_then_final_then_revision(self):
        players, teams = game()
        teams[0]['WL'] = None
        self.assertEqual(self.ingest(players, teams)['quarantined'], 1)
        teams[0]['WL'] = 'W'
        self.assertEqual(self.ingest(players, teams)['new_games'], 1)
        later = '2025-10-22T12:00:00+00:00'
        self.assertEqual(self.ingest(players[::-1], teams[::-1], later)['unchanged'], 1)
        players[0]['TOV'] = 1
        self.assertEqual(self.ingest(players, teams, later)['quarantined'], 1)
        frame = ingest.history_before(self.con, '2025-10-22', later, TIP)
        self.assertEqual(len(frame), 10)
        self.assertEqual(frame.TOV.sum(), 0)
        self.assertEqual(self.con.execute('SELECT COUNT(*) FROM player_game_quarantine').fetchone(), (2,))

    def test_strict_pregame_cutoffs(self):
        self.ingest(*game())
        for cutoff in ('2025-10-22T10:59:59Z', RECEIVED):
            self.assertTrue(ingest.history_before(self.con, '2025-10-22', cutoff, TIP).empty)
        with self.assertRaises(ValueError):
            ingest.history_before(self.con, '2025-10-22', TIP, TIP)
        with self.assertRaises(ValueError):
            ingest.history_before(self.con, '2025-10-22', '2025-10-22T15:00:00', TIP)
        with self.assertRaises(ValueError):
            ingest.history_before(self.con, '2025-10-23', RECEIVED, TIP)
        self.con.execute("UPDATE player_game_logs SET GAME_DATE='2025-10-22'")
        self.assertTrue(ingest.history_before(self.con, '2025-10-22', '2025-10-22T15:00:00Z', TIP).empty)

    def test_empty_or_changed_feed_never_replaces_history(self):
        self.ingest(*game())
        for payload in ({}, {'resultSets': []}, response(game()[0])['resultSets'],
                        {'resultSets': [{'headers': ['GAME_ID'], 'rowSet': [[]]}]}):
            with patch.object(ingest, 'get_json', return_value=payload), self.assertRaises(FeedError):
                ingest.ingest_season(self.con, '2025-26')
        self.assertEqual(self.con.execute('SELECT count(*) FROM player_game_logs').fetchone(), (10,))
        self.assertEqual(self.con.execute(
            'SELECT count(*) FROM player_ingest_runs WHERE success=0').fetchone(), (4,))


if __name__ == '__main__':
    unittest.main()
