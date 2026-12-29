"""Repository paths shared by the CLI, training commands and data collectors."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.toml"
DATA_DIR = ROOT / "Data"
MODEL_DIR = ROOT / "Models"
