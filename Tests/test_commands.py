"""Exercise the original command directories with no repository on PYTHONPATH."""

import subprocess
import sys
import unittest

from src.paths import ROOT


class CommandImports(unittest.TestCase):
    def test_imports_from_command_directories(self):
        for directory, modules in (
            ("Process-Data", "Get_Data Get_Odds_Data Create_Games Add_Days_Rest Fix_Odds_Date_Format"),
            ("Train-Models", "XGBoost_Model_ML XGBoost_Model_UO NN_Model_ML NN_Model_UO "
                             "Logistic_Regression_ML Logistic_Regression_UO"),
        ):
            with self.subTest(directory=directory):
                subprocess.run(
                    [sys.executable, "-E", "-c", "import " + ", ".join(modules.split())],
                    cwd=ROOT / "src" / directory,
                    check=True,
                )
