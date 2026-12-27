"""Leakage-resistant point-in-time forecasts and paper evaluation."""
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
ODDS = ROOT / "Data" / "OddsData.sqlite"
BUNDLE = ROOT / "Models" / "forecast.json"
EASTERN = ZoneInfo("America/New_York")
INJURY_BUNDLE = ROOT / "Models" / "candidates" / "injuries" / "forecast.json"
