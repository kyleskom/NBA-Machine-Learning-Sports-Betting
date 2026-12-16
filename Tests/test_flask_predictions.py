import unittest
from unittest.mock import patch

from Flask import app as web


class FlaskPredictionTests(unittest.TestCase):
    def test_board_keeps_pushes_and_moneyline_only_games(self):
        output = b"""Denver Nuggets (110) @ Boston Celtics (-120)
Atlanta Hawks (None) @ Miami Heat (+115)
Denver Nuggets (60.0%) vs Boston Celtics: PUSH 220 (51.0%)
Miami Heat (58.0%) vs Atlanta Hawks
Denver Nuggets EV: 26.0
Boston Celtics EV: -26.67
Atlanta Hawks EV: unavailable
Miami Heat EV: 24.7
"""
        with patch.object(web.subprocess, 'check_output', return_value=output):
            games = web.fetch_game_data()
        self.assertEqual(len(games), 2)
        push = games['Denver Nuggets:Boston Celtics']
        self.assertEqual(push['ou_pick'], 'PUSH')
        self.assertEqual(push['away_confidence'], '60.0')
        self.assertEqual(push['away_team_odds'], '110')
        moneyline = games['Atlanta Hawks:Miami Heat']
        self.assertIsNone(moneyline['ou_pick'])
        self.assertEqual(moneyline['home_confidence'], '58.0')
        self.assertEqual(moneyline['home_team_ev'], '24.7')
        self.assertFalse(moneyline.get('away_team_odds'))
        with patch.object(web, 'fetch_fanduel', return_value=games), \
             patch.object(web, 'fetch_draftkings', return_value={}), \
             patch.object(web, 'fetch_betmgm', return_value={}):
            response = web.app.test_client().get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'PUSH 220', response.data)
        self.assertIn(b'Miami Heat', response.data)
        self.assertEqual(response.data.count(b'class="game-card reveal"'), 2)

    def test_regular_totals_still_parse(self):
        for pick in ('OVER', 'UNDER'):
            with self.subTest(pick=pick):
                output = ('Denver Nuggets (110) @ Boston Celtics (-120)\n'
                          f'Boston Celtics (56.0%) vs Denver Nuggets: {pick} 231.5 (57.6%)\n')
                with patch.object(web.subprocess, 'check_output', return_value=output.encode()):
                    game = web.fetch_game_data()['Denver Nuggets:Boston Celtics']
                self.assertEqual(game['ou_pick'], pick)
                self.assertEqual(game['ou_value'], '231.5')
                self.assertEqual(game['ou_confidence'], '57.6')
