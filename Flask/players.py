"""Tank01 roster and player profile requests and response formatting."""

import requests

HOST = "tank01-fantasy-stats.p.rapidapi.com"
PROFILE_SEASON = "2024"
TEAM_ABBREVIATIONS = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GS",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NO",
    "New York Knicks": "NY",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHO",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SA",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


class PlayerDataError(Exception):
    """The player provider is unavailable or returned an invalid response."""


def player_fields(player):
    return {
        "name": player.get("longName"),
        "headshot": player.get("nbaComHeadshot"),
        "position": player.get("pos"),
        "height": player.get("height"),
        "weight": player.get("weight"),
        "college": player.get("college"),
        "experience": player.get("exp"),
    }


def roster_entry(player):
    injury = player.get("injury") or {}
    status = injury.get("designation") if isinstance(injury, dict) else None
    if status and injury.get("description"):
        status = f"{status} - {injury['description']}"
    return {
        **player_fields(player),
        "shortName": player.get("shortName"),
        "injury": status or "Healthy",
        "jerseyNum": player.get("jerseyNum"),
        "playerId": player.get("playerID"),
        "birthDate": player.get("bDay"),
    }


class Tank01:
    def __init__(self, api_key):
        if not api_key:
            raise PlayerDataError
        self.headers = {"x-rapidapi-key": api_key, "x-rapidapi-host": HOST}

    def _get(self, endpoint, **params):
        try:
            response = requests.get(
                f"https://{HOST}/{endpoint}", headers=self.headers, params=params, timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError):
            raise PlayerDataError from None

        if not isinstance(payload, dict) or payload.get("statusCode") != 200:
            raise PlayerDataError
        body = payload.get("body")
        if not isinstance(body, dict):
            raise PlayerDataError
        return body

    def roster(self, abbreviation):
        roster = self._get("getNBATeamRoster", teamAbv=abbreviation).get("roster", [])
        if not isinstance(roster, list):
            raise PlayerDataError
        return [roster_entry(player) for player in roster if isinstance(player, dict)]

    def profile(self, player_id):
        info = self._get("getNBAPlayerInfo", playerID=player_id)
        history = self._get("getNBAGamesForPlayer", playerID=player_id, season=PROFILE_SEASON)
        player = {
            **player_fields(info),
            "number": info.get("jerseyNum"),
            "team": info.get("team"),
            "injury": info.get("injury") or "Healthy",
        }
        games = [g for g in history.values() if isinstance(g, dict) and g.get("gameID")]
        games.sort(key=lambda game: str(game["gameID"]), reverse=True)
        return player, games[:10]
