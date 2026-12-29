"""Convert an SBR scoreboard to the original home:away odds mapping."""

from src.Utils.Dictionaries import canonical_team


def parse_odds(games, sportsbook):
    odds = {}
    for game in games:
        home = canonical_team(game["home_team"])
        away = canonical_team(game["away_team"])
        odds[f"{home}:{away}"] = {
            "under_over_odds": (game.get("total") or {}).get(sportsbook),
            home: {"money_line_odds": (game.get("home_ml") or {}).get(sportsbook)},
            away: {"money_line_odds": (game.get("away_ml") or {}).get(sportsbook)},
        }
    return odds


class SbrOddsProvider:
    def __init__(self, sportsbook="fanduel", games=None):
        self.sportsbook = sportsbook
        self.games = games

    def get_odds(self):
        if self.games is None:
            from sbrscrape import Scoreboard

            self.games = getattr(Scoreboard(sport="NBA"), "games", None) or []
        return parse_odds(self.games, self.sportsbook)
