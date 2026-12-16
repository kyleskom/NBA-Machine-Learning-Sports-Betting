import importlib
import io
import sqlite3
import unittest
from contextlib import redirect_stdout
from datetime import date
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import main
from scripts import check_feature_alignment
from src.Predict import NN_Runner as nn, XGBoost_Runner as xgb
from src.Utils.features import XGB_ML_FEATURES
from src.Utils.snapshots import days_rest


class ReviewTests(unittest.TestCase):
    def test_incomplete_quotes_keep_moneylines_and_align_totals(self):
        games = [('A', 'B'), ('C', 'D')]
        frame = pd.DataFrame(np.ones((2, 106)), columns=XGB_ML_FEATURES)
        for runner in (nn.nn_runner, xgb.xgb_runner):
            with self.subTest(runner=runner.__name__):
                ml, totals = Mock(), Mock()
                ml.predict.return_value = np.array([[0.3, 0.7], [0.6, 0.4]])
                totals.predict.return_value = np.array([[0.1, 0.1, 0.8]])
                output = io.StringIO()
                with patch.multiple(nn, deinit=Mock(), _model=ml, _ou_model=totals), \
                     patch.multiple(xgb, deinit=Mock(), xgb_ml=ml, xgb_uo=totals,
                                    xgb_ml_calibrator=None, xgb_uo_calibrator=None), \
                     patch.object(xgb.xgb, 'DMatrix', side_effect=lambda data: data), \
                     redirect_stdout(output):
                    probs = runner(frame.values, [None, 220], frame, games,
                                   [None, -120], [110, None], False)
                    self.assertEqual(probs.shape, (2, 2))
                    self.assertEqual(totals.predict.call_args.args[0].shape, (1, 107))
                    self.assertTrue(np.isfinite(totals.predict.call_args.args[0]).all())
                    lines = output.getvalue().splitlines()
                    self.assertIn('PUSH', lines[1])
                    self.assertIn('220', lines[1])
                    self.assertNotIn('None', output.getvalue())
                    self.assertNotIn('nan', output.getvalue().lower())
                    self.assertIn('B EV:', output.getvalue())
                    totals.reset_mock()
                    runner(frame.values, [None, None], frame, games,
                           [None, -120], [110, None], True)
                    totals.predict.assert_not_called()
                    self.assertIn('Fraction of Bankroll', output.getvalue())

    def test_partial_snapshot_keeps_games_and_prices_aligned(self):
        from types import SimpleNamespace
        teams = ['Boston Celtics', 'Denver Nuggets']
        df = pd.DataFrame([dict.fromkeys(main.XGB_ML_FEATURES[:52], i) for i in (12, 34)])
        df['TEAM_NAME'] = teams
        odds = {}
        for home, away in [('Philadelphia 76ers', 'Milwaukee Bucks'), tuple(teams)]:
            odds[f'{home}:{away}'] = {'under_over_odds': 210 if home == teams[0] else 240,
                                      home: {'money_line_odds': -115}, away: {'money_line_odds': 110}}
        args = SimpleNamespace(odds='kalshi', date='2024-10-23', markets=False, nn=False, xgb=True, A=False)
        with patch.object(main.PredictionMarketOddsProvider, 'get_odds', return_value=odds), \
             patch.object(main, 'get_json_data'), patch.object(main, 'to_data_frame', return_value=df), \
             patch.object(main, 'run_models', return_value={}) as run:
            main.main(args)
            self.assertEqual(run.call_args.args[4], [teams])
            self.assertEqual(run.call_args.args[2], [210])
            self.assertEqual(run.call_args.args[3].iloc[0][['GP', 'GP.1']].tolist(), [12, 34])
            df.drop(index=1, inplace=True)
            main.main(args)
            self.assertEqual(run.call_count, 1)

    def test_eastern_rest(self):
        day = date(2026, 10, 26)
        schedule = main.load_schedule(day)
        games = schedule[(schedule['Home Team'] == 'Atlanta Hawks') | (schedule['Away Team'] == 'Atlanta Hawks')]
        self.assertEqual(days_rest(games.Date, day), 2)

    def test_backfill_and_builder_select_same_table(self):
        reader = importlib.import_module('src.Process-Data.Create_Games')
        writer = importlib.import_module('src.Process-Data.Get_Odds_Data')
        with sqlite3.connect(':memory:') as con:
            for table in ('2023-24', '2023-24_new', 'odds_2023-24', 'odds_2023-24_new'):
                con.execute(f'CREATE TABLE "{table}" (Date TEXT)')
                self.assertEqual(writer.resolve_table(con, '2023-24'), reader.select_odds_table(con, '2023-24'))

    def test_live_diagnostic_uses_prior_day_without_manual_input(self):
        from src.Utils import tools
        with sqlite3.connect('file:Data/TeamData.sqlite?mode=ro', uri=True) as con:
            stats = pd.read_sql_query('SELECT * FROM "2026-01-06"', con)
        with patch.object(main, 'today_et', return_value=date(2026, 1, 7)), \
             patch.object(tools, 'get_json_data') as fetch, patch.object(tools, 'to_data_frame', return_value=stats), \
             patch.object(tools, 'get_todays_games_json'), \
             patch.object(tools, 'create_todays_games', return_value=[['Boston Celtics', 'Denver Nuggets']]):
            ml, totals = check_feature_alignment.load_live_frames()
            self.assertIn('DateTo=01%2F06%2F2026', fetch.call_args.args[0])
            self.assertEqual(ml.shape, (1, 106))
            for frame, drop in ((ml, check_feature_alignment.DROP_COLUMNS_ML),
                                (totals, check_feature_alignment.DROP_COLUMNS_UO)):
                columns = check_feature_alignment.get_training_columns('dataset_2012-26', drop)
                self.assertEqual(frame.columns.tolist(), columns)
            self.assertEqual(totals.columns[-3:].tolist(), ['OU', 'Days-Rest-Home', 'Days-Rest-Away'])
