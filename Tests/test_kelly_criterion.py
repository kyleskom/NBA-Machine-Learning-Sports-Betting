import unittest

from src.Utils import Kelly_Criterion


class TestKellyCriterion(unittest.TestCase):
    def test_percentage_of_bankroll(self):
        cases = [
            ("rounded payout", -110, .6, 16.04),
            ("zero floor", -110, .4, 0),
            ("underdog", 400, .35, 18.75),
            ("favorite", -500, .85, 10),
            ("even money", 100, .99, 98),
        ]
        for name, price, probability, expected in cases:
            with self.subTest(name=name):
                result = Kelly_Criterion.calculate_kelly_criterion(price, probability)
                self.assertEqual(result, expected)
