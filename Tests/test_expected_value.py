import unittest

from src.Utils import Expected_Value


class TestExpectedValue(unittest.TestCase):
    def test_value_per_hundred(self):
        cases = [
            ("favorite", .76, -200, 14),
            ("large favorite", .3, -500, -64),
            ("underdog", .6, 250, 110),
            ("negative edge", .2, -200, -70),
            ("fractional probability", .8137, -200, 22.05),
            ("repeating payout", .2175, -550, -74.30),
            ("long shot", .5298, 1000, 482.78),
            ("fractional profit", .638, 275, 139.25),
        ]
        for name, probability, price, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(Expected_Value.expected_value(probability, price), expected)
