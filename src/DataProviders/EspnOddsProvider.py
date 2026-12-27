"""Read the DraftKings pregame display on ESPN's dated NBA scoreboard."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re

import requests

from src.Players.identity import team_name
from src.forecast import EASTERN
from src.markets.normalize import MAX_PRICE_AGE, utc

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
BOOK = "draftkings"


def _available(row, *, event=False):
    if not isinstance(row, dict) or row.get("active") is False:
        return False
    flags = ("suspended", "suspended_at", "suspendedAt", "locked", "closed", "live", "delayed", "historical")
    if any(row.get(key) for key in flags):
        return False
    return event or str(row.get("status", "open")).strip().lower() in {"open", "active", "available"}


def _scheduled(row):
    status = row["status"]["type"]
    return (_available(row, event=True) and row.get("timeValid") is not False
            and status["state"] == "pre" and status["name"] == "STATUS_SCHEDULED"
            and status["completed"] is False and row["status"].get("period", 0) == 0)


def _pair(offer, market, sides):
    # On ESPN's *pregame* scoreboard, close is the displayed current line.
    # Never substitute open, even when only one side of close is missing.
    block = offer.get(market)
    if not _available(block):
        return None
    pair = []
    for side in sides:
        leg = block.get(side)
        if not _available(leg) or not _available(leg.get("close")):
            return None
        pair.append(leg["close"])
    return pair


def _game(event, day, fixtures):
    competition, = event["competitions"]
    if (not _scheduled(event) or not _scheduled(competition)
            or not str(event["id"]).isdigit() or event["id"] != competition["id"]):
        return None
    tip = utc(competition["date"])
    if (tip.astimezone(EASTERN).date() != day or tip != utc(event["date"])
            or tip != utc(competition.get("startDate", tip))):
        return None
    competitors = competition["competitors"]
    teams = {team["homeAway"]: team for team in competitors}
    if len(competitors) != 2 or set(teams) != {"home", "away"}:
        return None
    offers = [row for row in competition.get("odds", [])
              if row["provider"]["name"].strip().lower() == BOOK]
    if len(offers) != 1 or not _available(offers[0]) or not _available(offers[0]["provider"]):
        return None
    offer = offers[0]
    sides = ("home", "away")
    game = dict(source="espn", game_id=str(event["id"]), date=tip.isoformat(), status="scheduled")
    for side in sides:
        participant = teams[side]
        team = participant["team"]
        team_odds = offer[side + "TeamOdds"]
        if not _available(team_odds):
            return None
        quoted = team_odds["team"]
        if (participant.get("score") not in (None, "0", 0) or not team["id"]
                or team["id"] != quoted["id"] or team_name(team["displayName"]) != team_name(quoted["displayName"])):
            return None
        game[side + "_team"] = team_name(team["displayName"])
    if (game["home_team"], game["away_team"], tip) not in fixtures:
        return None
    prices = _pair(offer, "moneyline", sides)
    if not prices:
        return None
    for side, price in zip(sides, prices):
        if not re.fullmatch(r"[+-]?[0-9]+", str(price["odds"])):
            return None
        game[side + "_ml"] = {BOOK: int(price["odds"])}
    spread = _pair(offer, "pointSpread", sides)
    if spread:
        for side, leg in zip(sides, spread):
            game[side + "_spread"] = {BOOK: leg.get("line")}
            game[side + "_spread_odds"] = {BOOK: leg.get("odds")}
    total = _pair(offer, "total", ("over", "under"))
    if total:
        over, under = total
        line = str(over.get("line", "")).lower().removeprefix("o")
        if line == str(under.get("line", "")).lower().removeprefix("u"):
            game["total"] = {BOOK: line}
    return game


def scoreboard(day, scheduled):
    """One bounded full-slate read. HTTP freshness is not a book publication time."""
    try:
        response = requests.get(URL, params={"dates": day.strftime("%Y%m%d")},
                                timeout=(3, 8), allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"ESPN scoreboard HTTP {response.status_code}")
        if not 0 <= int(response.headers.get("Age", 0)) <= MAX_PRICE_AGE:
            raise RuntimeError("Stale ESPN scoreboard")
        if response.headers.get("Date"):
            served = utc(parsedate_to_datetime(response.headers["Date"]))
            if abs((datetime.now(timezone.utc) - served).total_seconds()) > MAX_PRICE_AGE:
                raise RuntimeError("Stale ESPN scoreboard")
        events = response.json()["events"]
        if not isinstance(events, list):
            raise ValueError("Expected a list of events")
    except (requests.RequestException, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise RuntimeError("ESPN scoreboard unavailable") from exc
    fixtures = set(scheduled)
    games = []
    for event in events:
        try:
            game = _game(event, day, fixtures)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            continue  # A malformed event must not hide the rest of the slate.
        if game:
            games.append(game)
    return games
