"""Bound the entire third-party scrape, including its internal fallback calls."""
import json
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo


def scoreboard(day):
    # sbrscrape 0.0.12 does not expose request timeouts. Isolate its unbounded
    # calls outside the web process without monkey-patching global requests.
    script = ("import json,sys; from sbrscrape import Scoreboard; "
              "print(json.dumps(Scoreboard(sport='NBA', date=sys.argv[1]).games))")
    try:
        result = subprocess.run([sys.executable, "-c", script, day.isoformat()],
                                capture_output=True, text=True, check=True, timeout=20)
        games = json.loads(result.stdout)
    except (subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("Sportsbook data unavailable") from exc
    if not isinstance(games, list) or not all(isinstance(g, dict) for g in games):
        raise ValueError("Invalid sportsbook response")
    return games


class SbrOddsProvider:
    def __init__(self, sportsbook="fanduel", day=None):
        self.sportsbook = sportsbook
        self.games = scoreboard(day or datetime.now(ZoneInfo("America/New_York")).date())

    def get_odds(self):
        result = {}
        for game in self.games:
            home, away = (game[k].replace("Los Angeles Clippers", "LA Clippers")
                          for k in ("home_team", "away_team"))
            result[f"{home}:{away}"] = {
                "under_over_odds": game.get("total", {}).get(self.sportsbook),
                home: {"money_line_odds": game.get("home_ml", {}).get(self.sportsbook)},
                away: {"money_line_odds": game.get("away_ml", {}).get(self.sportsbook)},
            }
        return result
