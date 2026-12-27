"""Local, fixed-cohort validation. Only real pre-tip receipts can initiate a paper signal."""
import argparse
from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import sleep

import pandas as pd

from src import markets
from src.markets import intelligence
from src.markets.normalize import stamp, utc
from src.markets.store import calendar
from src.Players import store
from src.Players.identity import team_id
from src.Players.reports import refresh_reports
from src.Utils.Expected_Value import edge, no_vig
from . import EASTERN, ROOT, capture, forward_models, late_lineups, pilot, scheduler
from .train import MIN_EDGE, metrics

DIRECTORY = ROOT / "Models/candidates/forward"
RULE = dict(version=1, edge=MIN_EDGE, min_books=3, min_minutes=30, max_minutes=90,
            delay=capture.DELAY, expiry=capture.EXPIRE, reference_minutes=2)
ARMS = ("xgb-platt", "xgb-anchored", "neural-platt", "neural-anchored")


def clock():
    return datetime.now(timezone.utc)


def freeze(con, directory):
    """Commit only a complete model set. Subsequent runs cannot move the cohort."""
    capture.initialize(con)
    con.execute("CREATE TABLE IF NOT EXISTS forward_trial (id INTEGER PRIMARY KEY CHECK(id=1), spec TEXT)")
    if not con.execute("SELECT 1 FROM forward_trial").fetchone():
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as staging:
            spec = forward_models.train(Path(staging))
            now = clock()
            day = now.astimezone(EASTERN).date()
            if spec["through"] >= day.isoformat():
                raise ValueError("Training data must end before registration day")
            cohort = pilot.select(calendar(day) or {}, now, RULE["max_minutes"])
            spec.update(started_at=stamp(now), cohort=cohort, rule=RULE)
            encoded = json.dumps(spec, sort_keys=True, allow_nan=False)
            with con:
                con.execute("INSERT INTO forward_trial VALUES (1,?)", (encoded,))
                Path(staging).rename(directory / sha256(encoded.encode()).hexdigest())
    return load(con, directory)


def load(con, directory):
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name='forward_trial'").fetchone():
        raise ValueError("Freeze the prospective trial first")
    row = con.execute("SELECT spec FROM forward_trial WHERE id=1").fetchone()
    if not row:
        raise ValueError("Incomplete trial registration")
    spec = json.loads(row[0])
    key = sha256(row[0].encode()).hexdigest()
    if spec["rule"] != RULE or forward_models.hashes(directory / key) != spec["files"]:
        raise ValueError("Changed trial rules or model files")
    return dict(spec, key=key)


def eligible(game, now, spec):
    """Use the median no-vig forecast input and retain all fresh execution prices."""
    tip = utc(game["scheduled_tip_utc"])
    lead = (tip - now).total_seconds() / 60
    if (game["reason"] or not RULE["min_minutes"] <= lead <= RULE["max_minutes"]
            or utc(game["received_at"]) <= utc(spec["started_at"])):
        return []
    quotes = [q for q in game["quotes"] if q["market"] == "moneyline"
              and q["age_seconds"] <= RULE["expiry"]]
    return quotes if len({q["book"] for q in quotes}) >= RULE["min_books"] else []


def fixtures(spec, day, games):
    pairs = {(team_id(g["home_team"]), team_id(g["away_team"]), utc(g["date"]))
             for g in spec["cohort"][str(day)]}
    return [g for g in games if (g["home_id"], g["away_id"], utc(g["scheduled_tip_utc"])) in pairs]


def forecasts(con, spec, directory, day, path, now):
    rows = []
    seen = {g for (g,) in con.execute("""SELECT game_id FROM decisions WHERE policy LIKE ?
        GROUP BY game_id HAVING count(DISTINCT policy)=?""", (policy(spec, "%"), len(ARMS)))}
    for g in fixtures(spec, day, markets.replay(con, day, now)):
        if g["game_id"] in seen:
            continue
        quotes = eligible(g, now, spec)
        if quotes:
            fair = median(no_vig(q["home_odds"], q["away_odds"]) for q in quotes)
            rows.append(dict(Date=str(day), Home=g["home"], Away=g["away"], game_id=g["game_id"],
                             books=sorted(q["book"] for q in quotes),
                             received=g["received_at"], tip=utc(g["scheduled_tip_utc"]), fair=fair))
    if not rows:
        return {}, []
    games = pd.DataFrame(rows)
    features, audit = forward_models.inputs(games, day, path, now)
    evidence = json.loads(audit.to_json(orient="records"))
    if features.empty:
        return {}, evidence
    probs = forward_models.predict(directory / spec["key"], spec, features, games.fair.loc[features.index])
    return {games.at[i, "game_id"]: dict(received=games.at[i, "received"], fair=games.at[i, "fair"],
                books=games.at[i, "books"], report=evidence[i],
                inputs=features.loc[i].to_dict(), models=row.to_dict())
            for i, row in probs.iterrows()}, evidence


def policy(spec, arm):
    return f"forward-{spec['key']}-{arm}"


def record(con, players, spec, day, predictions, now):
    """Recheck exact receipt, enrollment, tip and freshness after model runtime."""
    games = capture.observe(players, day, markets.replay(con, day, now), now)
    predictions_by_arm = {arm: [] for arm in ARMS}
    for game in fixtures(spec, day, games):
        result = predictions.get(game["game_id"])
        if not result or result["received"] != game["received_at"]:
            continue
        quotes = eligible(game, now, spec)
        if sorted(q["book"] for q in quotes) != result["books"]:
            continue
        game["forward"] = result
        for quote in quotes:
            for arm in ARMS:
                predictions_by_arm[arm].append(dict(quote, game_id=game["game_id"],
                    tip=game["scheduled_tip_utc"], model=arm, home_probability=result["models"][arm]))
    return {arm: capture.record(con, deepcopy(games), offers, now, policy=policy(spec, arm), first_only=True)
            for arm, offers in predictions_by_arm.items()}


def starters(spec, day, path, now):
    """Audit confirmations independently, even when no book offered a price."""
    rows = pd.DataFrame([dict(Date=str(day), Home=g["home_team"], Away=g["away_team"], tip=utc(g["date"]))
                         for g in spec["cohort"][str(day)]])
    reports = []
    for tip, games in rows.groupby("tip"):
        at = min(now, tip - timedelta(minutes=1))
        if at.astimezone(EASTERN).date() != day:
            continue
        data = late_lineups.starter_check(games, at, path=path)
        reports.extend(json.loads(data.to_json(orient="records")))
    return reports


def observe(con, players, path, spec, directory, day):
    today = clock().astimezone(EASTERN).date()
    if str(day) not in spec["cohort"] or day > today:
        raise ValueError("Use an enrolled current or earlier slate")
    reports = refresh_reports(players, str(day)) if day == today else {}
    receipts = [markets.collect(con, day)]
    now = clock()
    predictions, audit = forecasts(con, spec, directory, day, path, now)
    decisions = [record(con, players, spec, day, predictions, clock())]
    if any(g["paper_action"] == "signal" for batch in decisions[0].values() for g in batch):
        sleep(capture.DELAY + 5)
        receipts.append(markets.collect(con, day))
        decisions.append(record(con, players, spec, day, {}, clock()))
    return dict(real_money="PASS", reports=reports, requests=receipts, audit=audit, decisions=decisions,
                starters=starters(spec, day, path, clock()))


def grade(con, spec, arm, now):
    """Keep first forecasts including passes. Only separate, confirmed fills earn units."""
    name = policy(spec, arm)
    first = con.execute("""SELECT game_id, decided_at, evidence FROM decisions d
        WHERE policy=? AND decided_at<=? AND decided_at=(SELECT MIN(decided_at) FROM decisions
        WHERE game_id=d.game_id AND policy=d.policy)""", (name, stamp(now)))
    labels, estimates, market, pnl, closing = [], [], [], [], []
    forecasts_seen = signals = fills = 0
    for gid, when, evidence in first:
        game = json.loads(evidence)["game"]
        tip = utc(game["scheduled_tip_utc"])
        day = tip.astimezone(EASTERN).date()
        forecasts_seen += 1
        latest = next((g for g in markets.replay(con, day, now) if g["game_id"] == gid), None)
        if latest and latest["reason"] == "final" and utc(latest["scheduled_tip_utc"]) == tip <= now:
            labels.append(int(latest["home_score"] > latest["away_score"]))
            estimates.append(game["forward"]["models"][arm])
            market.append(game["forward"]["fair"])
        events = {k: (t, json.loads(v)) for k, t, v in con.execute(
            "SELECT stage, recorded_at, detail FROM ticket_events WHERE game_id=? AND policy=? AND recorded_at<=?",
            (gid, name, stamp(now)))}
        signals += "signal" in events
        if "fill" not in events:
            continue
        fills += 1
        filled, detail = events["fill"]
        benchmark = intelligence.close_benchmark(con, day, gid, tip, filled, now)
        if benchmark:
            p = benchmark["close_probability"]
            closing.append(edge(p if events["signal"][1]["side"] == "home" else 1 - p, detail["price"]))
        if "closed" in events and events["closed"][1]["status"] == "final":
            pnl.append(events["closed"][1]["units"])
    return dict(forecasts=forecasts_seen, finals=len(labels), signals=signals, fills=fills, settled=len(pnl),
                units=sum(pnl), roi=mean(pnl) if pnl else None, closing_pairs=len(closing),
                mean_clv=mean(closing) if closing else None,
                model=metrics(labels, estimates) if labels else None,
                market=metrics(labels, market) if labels else None)


def status(con, spec, now):
    slates = spec["cohort"]
    return dict(real_money="PASS", trial=spec["key"], trained_through=spec["through"],
                started=spec["started_at"], slates={d: len(games) for d, games in slates.items()},
                due=sum(utc(g["date"]) - timedelta(minutes=RULE["min_minutes"]) <= now
                        for games in slates.values() for g in games),
                arms={arm: grade(con, spec, arm, now) for arm in ARMS})


def jobs(con, spec, now):
    dates = {date.fromisoformat(day): games for day, games in spec["cohort"].items()}
    today = now.astimezone(EASTERN).date()
    if today in dates:
        tip = min(utc(g["date"]) for g in dates[today])
        deadline = tip - timedelta(hours=2)
        if now < deadline:
            yield scheduler.Job(tip - timedelta(hours=5), str(today), "forward-history", deadline)
    for job in scheduler.schedule(con, dates, now, utc(spec["started_at"])):
        if job.kind != "recheck" and job.day in spec["cohort"]:
            # The normal collection pilot has its own independent jobs and policies.
            yield scheduler.Job(job.due, job.day, "forward-" + job.kind, job.deadline)


def run(con, players, args, spec):
    """Optional foreground collection only. Stop after the last finals window."""
    from scripts.backfill_lineups import backfill, exclusive
    from src.Players.ingest import ingest_season

    def execute(job):
        day = date.fromisoformat(job.day)
        today = clock().astimezone(EASTERN).date()
        if day > today:
            return dict(request=markets.collect(con, day))
        if job.kind == "forward-history":
            year = day.year if day.month >= 7 else day.year - 1
            logs = ingest_season(players, f"{year}-{str(year + 1)[-2:]}", "Regular Season")
            with exclusive(args.players_db):
                rotations = list(backfill(players, day - timedelta(days=2), day - timedelta(days=1)))
            return dict(logs=logs, rotations=rotations)
        return observe(con, players, args.players_db, load(con, args.directory), args.directory, day)

    scheduler.initialize(con)
    last = max(utc(g["date"]) for slate in spec["cohort"].values() for g in slate)
    with scheduler.worker_lock(con):
        while (now := clock()) <= last + timedelta(hours=13):
            wait = scheduler.dispatch(con, list(jobs(con, spec, now)), now, execute)
            if wait:
                sleep(wait)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "observe", "run", "status"])
    parser.add_argument("--day", type=date.fromisoformat, default=clock().astimezone(EASTERN).date())
    parser.add_argument("--markets-db", type=Path, default=markets.DB_PATH)
    parser.add_argument("--players-db", type=Path, default=store.DB_PATH)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    with closing(markets.connect(args.markets_db)) as con:
        spec = (freeze if args.action == "freeze" else load)(con, args.directory)
        if args.action in ("observe", "run"):
            with closing(store.connect(args.players_db)) as players:
                if args.action == "run":
                    return run(con, players, args, spec)
                result = observe(con, players, args.players_db, spec, args.directory, args.day)
        else:
            result = status(con, spec, clock())
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
