"""Freeze the first 14 eligible Eastern slates and score the actual pre-tip evidence."""
from collections import Counter
from datetime import date, timedelta
import json
import math

from src import markets
from src.markets.normalize import stamp, utc
from src.Players.identity import team_id
from src.Players.reports import availability_as_of

LENGTH = 14
TARGET = .80


def start(con, calendar, now):
    """Never slide the cohort forward on restart, even after missed days."""
    con.execute("""CREATE TABLE IF NOT EXISTS capture_pilot (
        id INTEGER PRIMARY KEY CHECK(id=1), started_at TEXT NOT NULL, fixtures TEXT NOT NULL)""")
    if con.execute("SELECT 1 FROM capture_pilot").fetchone():
        return
    cohort = select(calendar, now)
    with con:
        con.execute("INSERT OR IGNORE INTO capture_pilot VALUES (1,?,?)", (stamp(now), json.dumps(cohort)))


def select(calendar, now, minutes=30):
    days = [day for day in sorted(calendar) if calendar[day] and
            min(utc(g["date"]) for g in calendar[day]) - timedelta(minutes=minutes) > now]
    if len(days) < LENGTH:
        raise ValueError(f"Need 14 scheduled slates with all {minutes}-minute cutoffs ahead")
    return {day.isoformat(): calendar[day] for day in days[:LENGTH]}


def load(con):
    row = con.execute("SELECT started_at, fixtures FROM capture_pilot WHERE id=1").fetchone()
    if not row:
        raise ValueError("Start the pilot first")
    return utc(row[0]), {date.fromisoformat(k): v for k, v in json.loads(row[1]).items()}


def fixtures(con, day, scheduled, now):
    """Keep missing fixtures. Incorporate newly observed games and revised tip times."""
    tips = {(team_id(g["home_team"]), team_id(g["away_team"])): utc(g["date"]) for g in scheduled}
    # A failed request carries the original CSV as a placeholder. It must
    # not undo a start time revision communicated by the sportsbook.
    for home, away, tip in con.execute("""
            SELECT home_id, away_id, scheduled_tip_utc FROM requests r JOIN events e ON r.id=e.request_id
            WHERE day=? AND received_at<=? AND status NOT IN ('missing','provider_failure')
            ORDER BY received_at""", (str(day), stamp(now))):
        tips[home, away] = utc(tip)
    for g in markets.replay(con, day, now):
        pair = g["home_id"], g["away_id"]
        if g["status"] not in ("missing", "provider_failure") or pair not in tips:
            tips[pair] = utc(g["scheduled_tip_utc"])
    return tips


def report(con, players, now):
    started, cohort = load(con)
    totals = {m: Counter(due=0, attempted=0, observed=0, moneyline=0, three_books=0, both_injury_reports=0,
                         both_lineups=0, before_start=0) for m in markets.WINDOWS}
    days = []
    for day, slate in cohort.items():
        tips = fixtures(con, day, slate, now)
        summary = dict(day=str(day), games=len(tips), completed=max(tips.values()) <= now,
                       due_30m=0, three_books_30m=0, books_30m=Counter(), missing_30m=[])
        days.append(summary)
        # Replay once per shared cutoff. Neither late reports nor later quotes
        # may turn an unobserved window into a hit.
        for tip in sorted(set(tips.values())):
            pairs = [pair for pair, t in tips.items() if t == tip]
            for minutes, counts in totals.items():
                cutoff = tip - timedelta(minutes=minutes)
                if cutoff > now:
                    continue
                counts["due"] += len(pairs)
                if cutoff < started:
                    counts["before_start"] += len(pairs)
                    continue
                earliest = max(started, cutoff - timedelta(seconds=300))
                if con.execute("SELECT 1 FROM requests WHERE day=? AND received_at BETWEEN ? AND ? LIMIT 1",
                               (str(day), stamp(earliest), stamp(cutoff))).fetchone():
                    counts["attempted"] += len(pairs)
                games = {(g["home_id"], g["away_id"]): g for g in markets.replay(con, day, cutoff)}
                teams = availability_as_of(players, str(day), cutoff, tip)["teams"]
                for pair in pairs:
                    game = games.get(pair)
                    books = set()
                    if game and utc(game["scheduled_tip_utc"]) == tip and utc(game["received_at"]) >= started:
                        age = (cutoff - utc(game["received_at"])).total_seconds()
                        counts["observed"] += 0 <= age <= 300 and game["reason"] not in ("provider_failure", "missing")
                        books = {q["book"] for q in game["quotes"] if q["market"] == "moneyline"}
                    counts["moneyline"] += bool(books)
                    counts["three_books"] += len(books) >= 3
                    counts["both_injury_reports"] += all(
                        teams[t]["injuries"]["status"] != "UNKNOWN" for t in pair)
                    counts["both_lineups"] += all(
                        teams[t]["lineups"]["status"] in ("PROJECTED", "CONFIRMED") for t in pair)
                    if minutes == 30:
                        summary["due_30m"] += 1
                        summary["three_books_30m"] += len(books) >= 3
                        summary["books_30m"].update(sorted(books))
                        if len(books) < 3:
                            summary["missing_30m"].append(dict(home_id=pair[0], away_id=pair[1],
                                books=sorted(books), reason=(game or {}).get("reason") or
                                ("insufficient_books" if game else "no_observation")))
    games = sum(d["games"] for d in days)
    complete = sum(d["completed"] for d in days)
    eligible = totals[30]["three_books"]
    required = math.ceil(games * TARGET)
    return dict(started_at=stamp(started), as_of=stamp(now), first_day=days[0]["day"], last_day=days[-1]["day"],
                scheduled_games=games, completed_slates=complete, slates=days, windows=totals,
                required_three_books_30m=required, three_books_30m=eligible,
                fraction_30m=eligible / totals[30]["due"] if totals[30]["due"] else None,
                target_met=eligible >= required if complete == LENGTH else None)
