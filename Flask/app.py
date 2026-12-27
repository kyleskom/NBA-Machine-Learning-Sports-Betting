"""Read-only forecast board and optional player lookups."""

from datetime import datetime
import os
from pathlib import Path
import re
import sqlite3
import sys
from zoneinfo import ZoneInfo

from flask import Flask, abort, jsonify, render_template, request
import requests

# Also support launching from inside Flask/ with "flask run".
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.Utils.Expected_Value import expected_value

app = Flask(__name__)
EASTERN = ZoneInfo("America/New_York")
BOOKS = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM"}
RAPIDAPI_HOST = "tank01-fantasy-stats.p.rapidapi.com"


@app.after_request
def response_headers(response):
    if response.mimetype in ("text/html", "application/json"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; "
        "script-src 'self' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.jsdelivr.net; "
        "font-src https://fonts.gstatic.com; img-src 'self' data: https://cdn.nba.com"
    )
    return response


def predict_all(books):
    from src.forecast.live import predict_all as predict
    return predict(books)


def book_lines(game):
    """Retain the scheduled home/away order regardless of the model favorite."""
    for side in ("away", "home"):
        prob = game["home_probability"] if side == "home" else 1 - game["home_probability"]
        price = game[f"{side}_odds"]
        yield {
            "team": game[side],
            "probability": prob,
            "price": price,
            "ev": expected_value(prob, price) if price is not None else None,
        }


@app.get("/")
def index():
    games = {}
    try:
        forecasts = predict_all(list(BOOKS))
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        app.logger.warning("Forecast unavailable (%s)", type(exc).__name__)
        forecasts = {}
    failures = BOOKS.keys() - forecasts.keys()
    for book in BOOKS:
        for game in forecasts.get(book, []):
            matchup = game["away"], game["home"]
            games.setdefault(matchup, {})[book] = dict(game, lines=list(book_lines(game)))

    html = render_template(
        "index.html", games=games, books=BOOKS, failures=failures,
        checked=datetime.now(EASTERN).strftime("%Y-%m-%d %H:%M %Z"),
        rosters_enabled=bool(os.environ.get("RAPIDAPI_KEY")),
    )
    return html, 503 if len(failures) == len(BOOKS) else 200


def ny_board(day, now):
    from src.markets.ny_capture import local_board
    return local_board(day, now)


@app.get("/ny")
def ny():
    """Private, read-only view. A refresh must never trigger provider traffic."""
    if (request.remote_addr not in ("127.0.0.1", "::1")
            or not re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?", request.host)
            or "Forwarded" in request.headers or "X-Forwarded-For" in request.headers):
        abort(403)
    from src.markets.ny_books import BOOKS as ny_books
    from src.markets.normalize import utc

    now = datetime.now(EASTERN)
    status = 200
    try:
        board = ny_board(now.date(), now)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        app.logger.warning("Local NY quotes unavailable (%s)", type(exc).__name__)
        board = dict(day=now.date().isoformat(), as_of=now.isoformat(), games=[],
                     issues=["The local price archive is unavailable."])
        status = 503

    def eastern(value):
        return utc(value).astimezone(EASTERN).strftime("%I:%M %p %Z").lstrip("0")

    return render_template("ny.html", board=board, books=ny_books, eastern=eastern), status


class RosterUnavailable(Exception):
    pass


@app.errorhandler(RosterUnavailable)
def roster_error(_exc):
    return jsonify(success=False, error="Player data is unavailable."), 502


def rapidapi_get(endpoint, **params):
    try:
        response = requests.get(
            f"https://{RAPIDAPI_HOST}/{endpoint}",
            headers={"x-rapidapi-key": os.environ["RAPIDAPI_KEY"], "x-rapidapi-host": RAPIDAPI_HOST},
            params=params, timeout=(3, 8), allow_redirects=False,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RosterUnavailable from exc
    if (response.status_code != 200 or not isinstance(data, dict)
            or data.get("statusCode") != 200 or not isinstance(data.get("body"), dict)):
        raise RosterUnavailable
    return data["body"]


def format_player(player, *, roster=False):
    injury = player.get("injury")
    status = None
    if isinstance(injury, dict) and injury.get("designation"):
        status = injury["designation"]
        if injury.get("description"):
            status = f"{status} – {injury['description']}"
    shot = player.get("nbaComHeadshot")
    return {
        "name": player.get("longName"), "position": player.get("pos"),
        "number": player.get("jerseyNum"), "team": player.get("team"),
        "height": player.get("height"), "weight": player.get("weight"),
        "experience": player.get("exp"), "college": player.get("college"),
        "jerseyNum": player.get("jerseyNum"), "shortName": player.get("shortName"),
        "playerId": player.get("playerID"), "birthDate": player.get("bDay"),
        "injury": status if roster else injury, "injuryStatus": status,
        "headshot": shot if isinstance(shot, str) and shot.startswith("https://cdn.nba.com/") else None,
    }


def disabled():
    return jsonify(success=False, error="Player lookups are disabled."), 503


@app.get("/team-data/<team_name>")
def team_data(team_name):
    if not os.environ.get("RAPIDAPI_KEY"):
        return disabled()
    abv = team_abbreviations.get(team_name)
    if not abv:
        return jsonify(success=False, error="Unknown team."), 404
    roster = rapidapi_get("getNBATeamRoster", teamAbv=abv).get("roster")
    if not isinstance(roster, list) or any(not isinstance(p, dict) for p in roster):
        raise RosterUnavailable
    return jsonify(success=True, players=[format_player(p, roster=True) for p in roster])


@app.get("/player-stats/<player_id>")
def player_stats(player_id):
    if not os.environ.get("RAPIDAPI_KEY"):
        return disabled()
    if not re.fullmatch(r"[0-9]{1,12}", player_id):
        return jsonify(success=False, error="Invalid player ID."), 400
    today = datetime.now(EASTERN)
    season = today.year if today.month >= 10 else today.year - 1
    info = rapidapi_get("getNBAPlayerInfo", playerID=player_id)
    history = rapidapi_get("getNBAGamesForPlayer", playerID=player_id, season=str(season))
    games = list(history.values())
    if any(not isinstance(g, dict) or not isinstance(g.get("gameID"), str) for g in games):
        raise RosterUnavailable
    games.sort(key=lambda game: game["gameID"], reverse=True)
    return jsonify(success=True, games=games[:10], player=format_player(info))


team_abbreviations = {
    'Orlando Magic': 'ORL',
    'Minnesota Timberwolves': 'MIN',
    'Miami Heat': 'MIA',
    'Boston Celtics': 'BOS',
    'LA Clippers': 'LAC',
    'Los Angeles Clippers': 'LAC',
    'Denver Nuggets': 'DEN',
    'Detroit Pistons': 'DET',
    'Atlanta Hawks': 'ATL',
    'Cleveland Cavaliers': 'CLE',
    'Toronto Raptors': 'TOR',
    'Washington Wizards': 'WAS',
    'Phoenix Suns': 'PHO',
    'San Antonio Spurs': 'SA',
    'Chicago Bulls': 'CHI',
    'Charlotte Hornets': 'CHA',
    'Philadelphia 76ers': 'PHI',
    'New Orleans Pelicans': 'NO',
    'Sacramento Kings': 'SAC',
    'Dallas Mavericks': 'DAL',
    'Houston Rockets': 'HOU',
    'Brooklyn Nets': 'BKN',
    'New York Knicks': 'NY',
    'Utah Jazz': 'UTA',
    'Oklahoma City Thunder': 'OKC',
    'Portland Trail Blazers': 'POR',
    'Indiana Pacers': 'IND',
    'Milwaukee Bucks': 'MIL',
    'Golden State Warriors': 'GS',
    'Memphis Grizzlies': 'MEM',
    'Los Angeles Lakers': 'LAL'
}
