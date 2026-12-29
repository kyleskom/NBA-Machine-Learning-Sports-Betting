import pandas as pd
import requests

from src.processing.legacy_dates import parse_rest_date as get_date

from .Dictionaries import team_index_current

games_header = {
    'user-agent': 'Mozilla/5.0 (Windows NT 6.2; WOW64) AppleWebKit/537.36 (KHTML, like Gecko) '
                  'Chrome/57.0.2987.133 Safari/537.36',
    'Dnt': '1',
    'Accept-Encoding': 'gzip, deflate, sdch',
    'Accept-Language': 'en',
    'origin': 'http://stats.nba.com',
    'Referer': 'https://github.com'
}

data_headers = {
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "Origin": "https://www.nba.com",
    "Priority": "u=3, i",
    "Referer": "https://www.nba.com/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0.1 Safari/605.1.15"
}


def request_json(url, headers):
    """Handle transport and decode failures at the provider boundary."""
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"NBA request failed ({type(exc).__name__})")
        return {}
    return payload if isinstance(payload, dict) else {}


def get_json_data(url):
    return request_json(url, data_headers).get("resultSets", {})


def get_todays_games_json(url):
    scores = request_json(url, games_header).get("gs")
    if not isinstance(scores, dict) or 'g' not in scores:
        return None
    return scores.get("g") or []


def to_data_frame(data):
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return pd.DataFrame()
    return pd.DataFrame(data[0].get("rowSet"), columns=data[0].get("headers"))


def create_todays_games(input_list):
    def full_name(team):
        return f"{team['tc']} {team['tn']}"

    return [[full_name(game["h"]), full_name(game["v"])] for game in input_list]


def create_todays_games_from_odds(input_dict):
    games = []
    for key in input_dict:
        home, _, away = key.partition(":")
        if home in team_index_current and away in team_index_current:
            games.append([home, away])
    return games
