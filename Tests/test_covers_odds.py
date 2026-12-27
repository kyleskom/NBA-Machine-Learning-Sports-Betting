"""Synthetic public odds tables. No requests or archived provider data."""
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import unittest
from unittest.mock import patch

from src.DataProviders import CoversOddsProvider as covers
from src.forecast import live
from src.markets.normalize import utc


UPDATED = datetime(2031, 6, 3, 23, 58, tzinfo=timezone.utc)
DAY = UPDATED.date()
TIP = UPDATED + timedelta(minutes=32)
SCHEDULE = [("New York Knicks", "Brooklyn Nets", TIP)]
HEADER = '<div class="__updatedDate">Last updated Jun 3, 2031, 7:58 PM ET</div>'


def book(name, away, home, market="moneyline", lines=("", "")):
    # The table and links identify the market. Even moneyline cells can say data-type="spread".
    legs = []
    for side, odds, line in zip(("away", "home"), (away, home), lines):
        if odds is not None:
            legs.append(f"""
              <div class="td-cell {side}-cell">
                <a class="odds-cta {market} deeplink" data-enable-betslip="true"
                   data-linkcont="odds_click-{market}-{name.lower()}">
                  {line} <span class="American __american" style="display: block;">{odds}</span>
                  <span class="Decimal __decimal" style="display: none;">1.71</span>
                </a>
              </div>""")
    return f"""<td class="covers-CoversOdss-oddsTd liveOddsCell" data-book="{name}"
               data-game="910027" data-type="spread" data-date="1938294400">
               <div class="td-cell odds-book-image"><img alt="{name}"></div>
               {''.join(legs)}</td>"""


def table(cells, market="moneyline"):
    return f"""
    <table id="{market}-table" class="covers-odds-table">
      <tbody class="odds-tbody"><tr class="oddsGameRow">
        <td class="left-cell basketball">
          <div class="td-cell game-time"><span>Today, </span><span>20:30</span></div>
          <div class="odds-team-and-actions-teams">
            <div class="div-cell teams-div">
              <div class="td-cell away-cell "><a href="/sport/basketball/nba/matchup/910027">
                <strong>BK</strong><span class="team-score"> </span></a></div>
              <div class="td-cell home-cell "><a href="/sport/basketball/nba/matchup/910027">
                <strong>NY</strong><span class="team-score"> </span></a></div>
            </div>
            <div class="div-cell opening-lines-div">
              <div class="td-cell away-cell"><span class="American __american">+159</span></div>
              <div class="td-cell home-cell"><span class="American __american">-181</span></div>
            </div>
          </div>
          <button class="lineHistoryBrick" data-game="910027">Line Movement</button>
        </td>
        {cells}
      </tr></tbody>
    </table>"""


FD = book("FanDuel", "+127", "-146")
MGM = book("BetMGM", "+131", "-152")
SPREAD = table(book("FanDuel", "-103", "-117", "spread", ("+3.5", "-3.5")), "spread")
TOTAL = table(book("FanDuel", "-106", "-112", "total", ("o 227.5", "u 227.5")), "total")


class CoversOddsTests(unittest.TestCase):
    @patch.object(covers.requests, "get")
    def test_transport_limits_and_freshness(self, get):
        response = get.return_value.__enter__.return_value
        response.status_code = 200
        response.headers = {"Date": format_datetime(datetime.now(timezone.utc), usegmt=True)}
        response.iter_content.return_value = [HEADER.encode(), table(FD).encode()]
        self.assertEqual(len(covers.scoreboard(DAY, SCHEDULE)), 1)
        get.assert_called_once_with(covers.URL, headers={"Cache-Control": "no-cache"}, timeout=(3, 9),
                                    allow_redirects=False, stream=True)
        for changes in ({"Age": "301"}, {"Age": "-1"}, {"Date": "missing"}):
            with patch.dict(response.headers, changes), self.assertRaises(RuntimeError):
                covers.scoreboard(DAY, SCHEDULE)
        response.iter_content.return_value = [b"x" * 5_000_001]
        with self.assertRaisesRegex(RuntimeError, "Oversized"):
            covers.scoreboard(DAY, SCHEDULE)
        response.status_code = 403
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            covers.scoreboard(DAY, SCHEDULE)

    def test_public_prices_keep_each_book_and_use_eastern_time(self):
        page = HEADER + table(MGM + book("DraftKings", "+166", "-192") + FD) + SPREAD + TOTAL
        game, = covers.parse(page, DAY, SCHEDULE)
        self.assertEqual((game["source"], game["game_id"]), ("covers", "910027"))
        self.assertEqual((game["home_team"], game["away_team"]), SCHEDULE[0][:2])
        self.assertEqual(utc(game["date"]), TIP)
        self.assertEqual(utc(game["provider_time"]), UPDATED)
        self.assertEqual(game["home_ml"], {"fanduel": -146, "betmgm": -152})
        self.assertEqual(game["away_ml"], {"fanduel": 127, "betmgm": 131})
        rows = live.quotes([game], ["fanduel", "betmgm"], UPDATED + timedelta(minutes=1), SCHEDULE)
        fd, mgm = rows["fanduel"][0], rows["betmgm"][0]
        self.assertEqual((fd["total"], fd["home_handicap"]), (227.5, -3.5))
        self.assertEqual((mgm["total"], mgm["home_handicap"]), (None, None))

    def test_no_openers_or_pairs_assembled_from_different_books(self):
        cases = {
            "opening only": "",
            "unsupported book": book("DraftKings", "+166", "-192"),
            "split pair": book("FanDuel", "+127", None) + book("BetMGM", None, "-152"),
            "wrong book": FD.replace('data-book="FanDuel"', 'data-book="BetMGM"'),
            "mixed links": FD.replace("moneyline-fanduel", "moneyline-betmgm", 1),
            "disabled": FD.replace('data-enable-betslip="true"', 'data-enable-betslip="false"', 1),
            "wrong game": FD.replace('data-game="910027"', 'data-game="909999"'),
            "duplicate book": FD + FD,
        }
        for case, cells in cases.items():
            with self.subTest(case=case):
                self.assertEqual(covers.parse(HEADER + table(cells), DAY, SCHEDULE), [])

    def test_ambiguous_book_does_not_hide_another_books_prices(self):
        game, = covers.parse(HEADER + table(FD + MGM + book("FanDuel", "+110", "-120")), DAY, SCHEDULE)
        self.assertEqual(game["home_ml"], {"betmgm": -152})
        self.assertEqual(game["away_ml"], {"betmgm": 131})

    def test_only_empty_scores_and_exact_scheduled_matchups(self):
        page = HEADER + table(FD)
        for old, new in (("20:30", "20:35"), ("Today,", "Tomorrow,"), (">BK<", ">BOS<"),
                         ("/matchup/910027", "/matchup/909999"),
                         ('team-score"> ', 'team-score">0'), ('team-score"> ', 'team-score">13')):
            with self.subTest(change=new):
                self.assertEqual(covers.parse(page.replace(old, new, 1), DAY, SCHEDULE), [])
        self.assertEqual(covers.parse(page, DAY, []), [])
        self.assertEqual(covers.parse(page, DAY, [("Brooklyn Nets", "New York Knicks", TIP)]), [])

    def test_wrong_game_and_mismatched_total_do_not_affect_valid_moneyline(self):
        page = HEADER + table(FD) + TOTAL.replace("u 227.5", "u 228.5") + SPREAD.replace("910027", "909999")
        games = covers.parse(page, DAY, SCHEDULE)
        row, = live.quotes(games, ["fanduel"], UPDATED, SCHEDULE)["fanduel"]
        self.assertEqual((row["total"], row["home_handicap"]), (None, None))
        self.assertEqual((row["home_odds"], row["away_odds"]), (-146, 127))

    def test_board_metadata_and_moneyline_table_are_required(self):
        for page in (table(FD), HEADER + SPREAD + TOTAL, HEADER + table(FD) + table(MGM)):
            with self.assertRaises(ValueError):
                covers.parse(page, DAY, SCHEDULE)
        wrong_day = HEADER.replace("Jun 3", "Jun 2") + table(FD)
        self.assertEqual(covers.parse(wrong_day, DAY, SCHEDULE), [])

    def test_old_display_does_not_become_fresh_when_received(self):
        games = covers.parse(HEADER + table(FD), DAY, SCHEDULE)
        self.assertTrue(live.quotes(games, ["fanduel"], UPDATED + timedelta(minutes=5), SCHEDULE))
        for age in (-1, 301):
            with self.subTest(seconds=age), self.assertRaises(RuntimeError):
                live.quotes(games, ["fanduel"], UPDATED + timedelta(seconds=age), SCHEDULE)
