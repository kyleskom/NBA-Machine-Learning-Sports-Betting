"""Read full-game pregame prices from the public Covers NBA comparison board."""
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
import re
from xml.etree.ElementTree import Element, SubElement

import requests

from src.Players.identity import team_name
from src.forecast import EASTERN
from src.markets.normalize import MAX_PRICE_AGE, stamp, utc

URL = "https://www.covers.com/sport/basketball/nba/odds"
BOOKS = ("fanduel", "betmgm")
MARKETS = ("moneyline", "spread", "total")
SIDES = ("away", "home")


class _Board(HTMLParser):
    """Keep just the published timestamp and the three named tables."""

    def __init__(self):
        super().__init__()
        self.root = Element("board")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        if tag not in {"table", "tr", "td", "div", "strong", "a", "span"}:
            return
        attrs = {key: value or "" for key, value in attrs}
        if len(self.stack) == 1:
            table = tag == "table" and attrs.get("id") in {name + "-table" for name in MARKETS}
            timestamp = tag == "div" and "__updatedDate" in attrs.get("class", "").split()
            if not table and not timestamp:
                return
        self.stack.append(SubElement(self.stack[-1], tag, attrs))

    def handle_endtag(self, tag):
        if self.stack[-1].tag == tag:
            self.stack.pop()

    def handle_data(self, data):
        if len(self.stack) > 1:
            node = self.stack[-1]
            node.text = (node.text or "") + data


def _elements(node, tag, cls):
    return [elem for elem in node.iter(tag) if cls in elem.get("class", "").split()]


def _one(node, tag, cls):
    element, = _elements(node, tag, cls)
    return element


def _text(node):
    return " ".join(" ".join(node.itertext()).split())


def _fixture(row, day, scheduled):
    left = _one(row, "td", "left-cell")
    when = _text(_one(left, "div", "game-time"))
    clock = datetime.strptime(when, "Today, %H:%M").time()
    tip = datetime.combine(day, clock, EASTERN).astimezone(timezone.utc)
    teams = _one(left, "div", "teams-div")
    ids, names = set(), {}
    for side in SIDES:
        cell = _one(teams, "div", side + "-cell")
        link, = cell.iter("a")
        code, = link.iter("strong")
        match = re.fullmatch(r"/sport/basketball/nba/matchup/([0-9]+)", link.get("href", ""))
        if not match or _text(_one(link, "span", "team-score")):
            raise ValueError("Invalid matchup or game underway")
        ids.add(match[1])
        abbrev = _text(code)
        names[side] = team_name("BKN" if abbrev == "BK" else abbrev)
    event_id, = ids
    key = names["home"], names["away"], tip
    if key not in scheduled:
        raise ValueError("Unconfirmed matchup or tip time")
    return event_id, *key


def _pair(cell, market, book):
    # data-type can say "spread" on every table. Require both sportsbook
    # links to agree with the table ID instead of trusting column order.
    prices, lines = {}, {}
    for side in SIDES:
        leg = _one(cell, "div", side + "-cell")
        link = _one(leg, "a", "odds-cta")
        if (link.get("data-linkcont") != f"odds_click-{market}-{book}"
                or link.get("data-enable-betslip") == "false"
                or any({"locked", "disabled", "suspended", "closed"} & set(n.get("class", "").lower().split())
                       or n.get("aria-disabled") == "true" for n in (cell, leg, link))):
            raise ValueError("Unavailable quote")
        odds = _text(_one(link, "span", "American"))
        if not re.fullmatch(r"[+-][0-9]+", odds) or abs(int(odds)) < 100:
            raise ValueError("Invalid American odds")
        prices[side] = int(odds)
        lines[side] = (link.text or "").strip()
    if market == "moneyline":
        if any(lines.values()):
            raise ValueError("Unexpected handicap on moneyline")
        return {side + "_ml": prices[side] for side in SIDES}
    if market == "spread":
        return {side + "_spread": float(lines[side]) for side in SIDES} | {
            side + "_spread_odds": prices[side] for side in SIDES}
    over = re.fullmatch(r"o\s*([0-9]+(?:\.5|\.0)?)", lines["away"], re.I)
    under = re.fullmatch(r"u\s*([0-9]+(?:\.5|\.0)?)", lines["home"], re.I)
    if not over or not under or float(over[1]) != float(under[1]):
        raise ValueError("Inconsistent totals")
    return dict(total=float(over[1]), over_odds=prices["away"], under_odds=prices["home"])


def parse(html, day, scheduled):
    page = _Board()
    page.feed(html)
    page.close()
    # Last updated is the board publication minute. Each cell's data-date
    # varies by line and is not a confirmed book publication/receipt time.
    updated = _text(_one(page.root, "div", "__updatedDate"))
    published = datetime.strptime(updated, "Last updated %b %d, %Y, %I:%M %p ET").replace(tzinfo=EASTERN)
    if published.date() != day:
        return []
    fixtures, games = set(scheduled), {}
    for market in MARKETS:
        tables = page.root.findall(f"./table[@id='{market}-table']")
        if len(tables) != 1:
            if market == "moneyline":
                raise ValueError("Missing or ambiguous moneyline table")
            continue
        seen = set()
        for row in _elements(tables[0], "tr", "oddsGameRow"):
            try:
                key = _fixture(row, day, fixtures)
            except (ValueError, TypeError):
                continue
            event_id, home, away, tip = key
            if key in seen:
                raise ValueError("Ambiguous game in Covers table")
            seen.add(key)
            if market == "moneyline":
                games[key] = dict(game_id=event_id, home_team=home, away_team=away, date=stamp(tip),
                                  status="scheduled", source="covers", provider_time=stamp(published))
            if key not in games:
                continue
            cells = _elements(row, "td", "liveOddsCell")
            counts = Counter(cell.get("data-book", "").lower() for cell in cells)
            for cell in cells:
                book = cell.get("data-book", "").lower()
                if book not in BOOKS or counts[book] != 1 or cell.get("data-game") != event_id:
                    continue
                try:
                    pair = _pair(cell, market, book)
                except (ValueError, TypeError):
                    continue
                for field, value in pair.items():
                    games[key].setdefault(field, {})[book] = value
    return [game for game in games.values() if game.get("home_ml")]


def scoreboard(day, scheduled):
    try:
        # An intermediary may serve an older board with a current HTTP Date.
        # Ask it to revalidate and independently check the page's update time.
        with requests.get(URL, headers={"Cache-Control": "no-cache"}, timeout=(3, 9),
                          allow_redirects=False, stream=True) as response:
            if response.status_code != 200:
                raise RuntimeError(f"Covers board HTTP {response.status_code}")
            age = int(response.headers.get("Age", 0))
            served = utc(parsedate_to_datetime(response.headers["Date"]))
            if (not 0 <= age <= MAX_PRICE_AGE
                    or abs((datetime.now(timezone.utc) - served).total_seconds()) > MAX_PRICE_AGE):
                raise RuntimeError("Stale Covers response")
            content = bytearray()
            for chunk in response.iter_content(65536):
                content.extend(chunk)
                if len(content) > 5_000_000:
                    raise RuntimeError("Oversized Covers response")
        return parse(content.decode("utf-8"), day, scheduled)
    except (requests.RequestException, KeyError, ValueError, TypeError, OverflowError) as exc:
        raise RuntimeError("Covers board unavailable") from exc
