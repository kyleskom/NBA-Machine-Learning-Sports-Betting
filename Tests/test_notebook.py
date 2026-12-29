import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.paths import ROOT


class TestNotebook(unittest.TestCase):
    def test_two_independent_setups(self):
        notebook = json.loads((ROOT / "ColabNotebook.ipynb").read_text())
        setup, run = ["".join(cell["source"]) for cell in notebook["cells"]
                      if cell["cell_type"] == "code"]
        with tempfile.TemporaryDirectory() as base, patch.object(subprocess, "run") as command:
            unrelated = Path(base) / "untouched"
            unrelated.write_text("safe")
            projects = []
            for _ in range(2):
                context = {}
                with patch.object(tempfile, "tempdir", base):
                    exec(setup, context)
                    exec(run, context)
                project = context["project"]
                self.assertEqual(project.parent, Path(base))
                projects.append(project)
                clone, create, install, predict = command.call_args_list
                for item in command.call_args_list:
                    self.assertEqual(item.kwargs, {"cwd": project, "check": True})
                self.assertEqual(clone.args[0][:2], ("git", "clone"))
                self.assertIn("venv", create.args[0])
                self.assertEqual(install.args[0][-2:], ("-r", "requirements.txt"))
                self.assertEqual(predict.args[0][1:], ("main.py", "-xgb", "-odds=fanduel"))
                command.reset_mock()
            self.assertNotEqual(*projects)
            self.assertEqual(unrelated.read_text(), "safe")
