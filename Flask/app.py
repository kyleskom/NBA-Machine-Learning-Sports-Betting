"""Routes for the prediction board, team rosters and player profiles."""

import os
import sys
import time
from datetime import date
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template

# Support the documented "cd Flask && flask run" as well as importing Flask.app.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Flask.players import TEAM_ABBREVIATIONS, PlayerDataError, Tank01

app = Flask(__name__)
SPORTSBOOKS = ("fanduel", "draftkings", "betmgm")


def predict_board(sportsbook):
    # Don't import the prediction stack for roster and profile requests.
    from main import predict_board as predict

    return predict(sportsbook)


def get_ttl_hash(seconds=600):
    return round(time.time() / seconds)


@lru_cache(maxsize=2 * len(SPORTSBOOKS))
def fetch_game_data(sportsbook, ttl_hash):
    """Cache one ordered slate per book and refresh period."""
    return {(game.away, game.home): game for game in predict_board(sportsbook)}


def book_card(game):
    if game is None:
        return None

    def line(team, odds, ev):
        return {
            "team": team,
            "odds": f"+{odds}" if odds is not None and odds > 0 else odds,
            "ev": 0.0 if ev == 0 else ev,  # Avoid displaying rounded -0.0.
            "confidence": round(game.confidence, 1) if team == game.winner else None,
        }

    return {
        "lines": (
            line(game.away, game.away_odds, game.away_ev),
            line(game.home, game.home_odds, game.home_ev),
        ),
        "ou_pick": game.ou_pick,
        "total": game.total,
        "ou_confidence": game.ou_confidence,
    }


def get_board():
    period = get_ttl_hash()
    slates = {}
    for book in SPORTSBOOKS:
        try:
            slates[book] = fetch_game_data(book, period)
        except Exception as error:
            # A broken provider must not take down other books or expose credentials.
            app.logger.warning("Predictions unavailable for %s (%s)", book, type(error).__name__)
            slates[book] = {}

    cards = []
    teams = {}
    for matchup, game in slates["fanduel"].items():
        for name in matchup:
            teams[name] = name.replace(" ", "-").lower()
        cards.append({
            "teams": matchup,
            "lean": game.winner,
            "confidence": round(game.confidence, 1),
            "books": {book: book_card(slate.get(matchup)) for book, slate in slates.items()},
        })
    return cards, teams


@app.route("/")
def index():
    cards, teams = get_board()
    return render_template("index.html", today=date.today(), cards=cards, teams=teams)


def player_client():
    return Tank01(app.config.get("RAPIDAPI_KEY", os.getenv("RAPIDAPI_KEY")))


@app.route("/team-data/<team_name>")
def team_data(team_name):
    abbreviation = TEAM_ABBREVIATIONS.get(team_name)
    if not abbreviation:
        return jsonify(success=False, error=f"Team abbreviation not found for {team_name}")
    try:
        return jsonify(success=True, players=player_client().roster(abbreviation))
    except PlayerDataError:
        return jsonify(success=False, error="Failed to fetch team data")


@app.route("/player-stats/<player_id>")
def player_stats(player_id):
    try:
        player, games = player_client().profile(player_id)
        return jsonify(success=True, player=player, games=games)
    except PlayerDataError:
        return jsonify(success=False, error="Failed to fetch player data")
