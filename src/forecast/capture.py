"""Collect a slate, join pre-tip NBA reports, and log a separate paper control."""
import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import sqlite3

from src import markets
from src.markets.normalize import stamp, utc
from src.Players import store
from src.Players.reports import availability_as_of, refresh_reports
from src.Utils.Expected_Value import edge, net_odds, no_vig
from . import BUNDLE, EASTERN
from .live import forecast
from .train import MIN_EDGE

# One simulated moneyline signal per game across books. A fresh, later
# observation must confirm the price before it can count as paper exposure.
POLICY = "same-book-ml-2pct-v1"
DELAY, EXPIRE = 30, 120


def initialize(con):
    con.executescript("""
        CREATE TABLE IF NOT EXISTS decisions (
            game_id TEXT, policy TEXT, decided_at TEXT, evidence TEXT NOT NULL,
            PRIMARY KEY(game_id, policy, decided_at));
        CREATE TABLE IF NOT EXISTS ticket_events (
            game_id TEXT, policy TEXT, stage TEXT, recorded_at TEXT, detail TEXT NOT NULL,
            PRIMARY KEY(game_id, policy, stage),
            FOREIGN KEY(game_id,policy,recorded_at) REFERENCES decisions);
    """)


def observe(players, day, games, now):
    """Attach only reports that were observable at this cutoff for this game."""
    by_tip = {}
    for game in games:
        tip = utc(game["scheduled_tip_utc"])
        game["availability"] = {}
        if tip <= now or game["status"] in {"started", "final", "invalid_final"}:
            continue
        if tip not in by_tip:
            by_tip[tip] = availability_as_of(players, day.isoformat(), now, tip)
        game["availability"] = {
            side: by_tip[tip]["teams"][game[side + "_id"]] for side in ("home", "away")
        }
        game["changes"] = [change for change in by_tip[tip]["changes"]
                           if change["team_id"] in (game["home_id"], game["away_id"])]
    return games


def score(games, day):
    """Use one batch of prior-day team stats for all same-book estimates."""
    rows = []
    for game in games:
        if game["reason"] or day != datetime.now(EASTERN).date():
            continue
        for q in game["quotes"]:
            if q["market"] == "moneyline":
                rows.append(dict(game_id=game["game_id"], home=game["home"], away=game["away"],
                                 tip=game["scheduled_tip_utc"], observed=q["received_at"], **q,
                                 fair=no_vig(q["home_odds"], q["away_odds"]), total=None))
    if not rows:
        return [], None
    try:
        return forecast(rows, day, json.loads(BUNDLE.read_text())), None
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as exc:
        return [], type(exc).__name__


def select_price(game, predictions):
    """A prediction applies only to its exact snapshot, book and tip."""
    offers = []
    for q in game["quotes"]:
        if q["market"] != "moneyline" or q["age_seconds"] > EXPIRE:
            continue
        for p in predictions:
            if (p["game_id"] != game["game_id"] or p["tip"] != game["scheduled_tip_utc"]
                    or any(p[k] != q[k] for k in ("book", "received_at", "source_hash"))):
                continue
            q["model"] = p["model"]
            q["home_probability"] = p["home_probability"]
            for side, probability in [("home", p["home_probability"]), ("away", 1-p["home_probability"])]:
                price = q[side + "_odds"]
                offers.append(dict(ev=edge(probability, price), side=side, price=price, book=q["book"],
                                   tip=p["tip"], model=p["model"], probability=probability,
                                   delay_seconds=DELAY, expires_seconds=EXPIRE))
    return max(offers, key=lambda o: o["ev"], default=None)


def transition(con, game, history, now, best):
    """Return the next immutable paper event, if any."""
    if "signal" not in history:
        if best and best["ev"] >= MIN_EDGE and not game["reason"]:
            return "signal", best
        return None
    if "closed" in history:
        return None
    when, signal = history["signal"]
    reason = game["reason"]
    if signal["tip"] != game["scheduled_tip_utc"] or reason in {"postponed", "cancelled", "canceled"}:
        return "closed", dict(status="void", reason="schedule_change")
    if "fill" in history:
        if reason == "final" and now >= utc(signal["tip"]):
            home_win = game["home_score"] > game["away_score"]
            won = (signal["side"] == "home") == home_win
            units = net_odds(history["fill"][1]["price"]) if won else -1.
            return "closed", dict(status="final", units=units)
        return None
    elapsed = (now - when).total_seconds()
    if elapsed > signal["expires_seconds"] or now >= utc(signal["tip"]):
        return "closed", dict(status="void", reason="expired")
    if elapsed < signal["delay_seconds"]:
        return None
    if reason:
        return "closed", dict(status="void", reason=reason)
    if (utc(game["received_at"]) - when).total_seconds() < signal["delay_seconds"]:
        return None
    # A separate markets-only run may already have observed the recheck.
    # Do not silently skip that response in favor of a later, better price.
    day = utc(signal["tip"]).astimezone(EASTERN).date()
    due = when + timedelta(seconds=signal["delay_seconds"])
    if con.execute("SELECT 1 FROM requests WHERE day=? AND received_at>=? AND received_at<? LIMIT 1",
                   (day.isoformat(), stamp(due), game["received_at"])).fetchone():
        return "closed", dict(status="void", reason="missed_recheck")
    quote = next((q for q in game["quotes"] if q["market"] == "moneyline"
                  and q["book"] == signal["book"]), None)
    if not quote or quote["age_seconds"] > EXPIRE:
        return "closed", dict(status="void", reason="unavailable")
    price = quote[signal["side"] + "_odds"]
    if net_odds(price) < net_odds(signal["price"]):
        return "closed", dict(status="void", reason="worse_price", price=price)
    return "fill", dict(price=price, received_at=quote["received_at"])


def record(con, games, predictions, now, error=None, *, policy=POLICY, first_only=False):
    """Serialize writers. Repeating a cutoff cannot place a second paper ticket."""
    summaries = []
    at = stamp(now)
    with con:
        con.execute("BEGIN IMMEDIATE")
        for game in games:
            key = game["game_id"], policy
            last = con.execute("SELECT MAX(decided_at) FROM decisions WHERE game_id=? AND policy=?", key).fetchone()[0]
            if last and last >= at:
                continue
            history = {stage: (utc(when), json.loads(detail)) for stage, when, detail in con.execute(
                "SELECT stage, recorded_at, detail FROM ticket_events WHERE game_id=? AND policy=?", key)}
            if first_only and last and (not history or "closed" in history):
                continue
            best = select_price(game, predictions)
            if first_only and not history and (not best or game["reason"]):
                continue
            event = transition(con, game, history, now, best)
            reason = game["reason"]
            if event:
                reason = event[1].get("reason")
            elif not reason:
                if history:
                    reason = "already_signaled"
                elif error:
                    reason = "forecast_error"
                else:
                    reason = "below_threshold" if best else "no_fresh_forecast"
            info = dict(real_money="PASS", paper_action=event[0] if event else "pass",
                        paper_reason=reason, selected=best, forecast_error=error)
            con.execute("INSERT INTO decisions VALUES (?,?,?,?)",
                        (*key, at, json.dumps(dict(**info, game=game), allow_nan=False)))
            if event:
                con.execute("INSERT INTO ticket_events VALUES (?,?,?,?,?)",
                            (*key, event[0], at, json.dumps(event[1], allow_nan=False)))
            availability = {}
            for side, team in game["availability"].items():
                availability[side] = {k: v["status"] for k, v in team.items()}
                availability[side]["unmatched_injuries"] = [
                    r["player_name"] for r in team["injuries"]["records"] if not r["player_id"]]
            books = sorted(q["book"] for q in game["quotes"] if q["market"] == "moneyline")
            summaries.append(dict(game_id=key[0], home=game["home"], away=game["away"],
                                  books=books, availability=availability, **info, ticket_event=event))
    return summaries


def capture(con, players, day, *, reports=None, forecast_enabled=True):
    if reports is None:
        reports = refresh_reports(players, day.isoformat())
    request = markets.collect(con, day)
    predictions, error = [], None
    if forecast_enabled:
        predictions, error = score(markets.replay(con, day, datetime.now(timezone.utc)), day)
    # Recheck start times and quote age after any network/forecast delay.
    now = datetime.now(timezone.utc)
    games = observe(players, day, markets.replay(con, day, now), now)
    decisions = record(con, games, predictions, now, error)
    return dict(reports=reports, request=request, decisions=decisions, forecast_error=error,
                coverage=markets.coverage(con, day, now))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=date.fromisoformat, default=datetime.now(EASTERN).date())
    parser.add_argument("--markets-db", default=markets.DB_PATH)
    parser.add_argument("--players-db", default=store.DB_PATH)
    parser.add_argument("--as-of", type=datetime.fromisoformat, help="Offline replay only. Specify a UTC offset.")
    args = parser.parse_args()
    if args.as_of and args.as_of.utcoffset() is None:
        parser.error("--as-of requires a UTC offset")
    with closing(markets.connect(args.markets_db)) as con, closing(store.connect(args.players_db)) as players:
        if args.as_of:
            games = markets.replay(con, args.day, args.as_of)
            result = dict(games=observe(players, args.day, games, args.as_of),
                          coverage=markets.coverage(con, args.day, args.as_of))
        else:
            initialize(con)
            result = capture(con, players, args.day)
    print(json.dumps(result, indent=2))
    if not args.as_of and (result["request"]["outcome"] not in {"ok", "empty_slate"}
                           or any(r["status"] != "updated" for r in result["reports"].values())
                           or result["forecast_error"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
