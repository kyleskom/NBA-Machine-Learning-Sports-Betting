"""NBA historical report slots and regular-season and playoff UTC schedules."""
from datetime import date, datetime, time, timedelta
from time import sleep

import pandas as pd

from src.forecast import ROOT
from . import nba_reports as nba
from .identity import team_id
from .reports import import_report
from .store import timestamp

OLD_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{:%Y-%m-%d_%I%p}.pdf"


def schedule(root=ROOT / "Data", *, include_history=True):
    parts = []
    for file in sorted(root.glob("nba-????-UTC.csv")):
        data = pd.read_csv(file, usecols=["Date", "Home Team", "Away Team"])
        tips = pd.to_datetime(data.Date, format="%d/%m/%Y %H:%M", utc=True)
        parts.append(pd.DataFrame(dict(Date=tips.dt.tz_convert(nba.EASTERN).dt.strftime("%Y-%m-%d"),
                                       tip=tips, Home=data["Home Team"], Away=data["Away Team"])))
    base = pd.concat(parts, ignore_index=True).drop_duplicates()
    supplement = root / "nba-history-UTC.csv"
    if include_history and supplement.is_file():
        extra = pd.read_csv(supplement, usecols=["Date", "tip", "Home", "Away"])
        extra["tip"] = pd.to_datetime(extra.tip, utc=True)
        # A postponed game's original schedule can put a team in two games
        # on one day. Prefer the official matchup checked against the final.
        played = {(r.Date, team_id(name)) for r in extra.itertuples() for name in (r.Home, r.Away)}
        keep = [all((r.Date, team_id(name)) not in played
                    for name in (r.Home, r.Away) if name != "To be announced") for r in base.itertuples()]
        base = base.loc[keep]
        return pd.concat([base, extra], ignore_index=True)
    return base


def slots(day, report_hour=16):
    # Earlier hourly filenames omit the minute although the printed time is :30.
    slot = datetime.combine(day, time(report_hour, 30), nba.EASTERN)
    formats = (OLD_URL, nba.PDF_URL) if day.year < 2026 else (nba.PDF_URL, OLD_URL)
    return slot, [fmt.format(slot) for fmt in formats]


def recover(con, day, report_hour=16):
    slot, urls = slots(day, report_hour)
    if slot + timedelta(minutes=15) > nba.utc_now():
        raise ValueError("The archive slot has not closed yet")
    if con.execute("""SELECT 1 FROM player_report_snapshots WHERE game_date=? AND
        source='nba_official_pdf' AND kind='injuries' AND source_url IN (?,?)""",
                   (day.isoformat(), *urls)).fetchone():
        return {"status": "cached"}
    outside_slot = False
    for url in urls:
        snapshot = nba.fetch_injury_pdf(url, day.isoformat(), timeout=12)
        if snapshot is None:
            continue
        payload, fetched = snapshot
        if not slot <= payload["published_at"] < slot + timedelta(minutes=15):
            outside_slot = True
            continue
        saved = import_report(con, payload, "injuries", "nba_official_pdf", fetched)
        return dict(status="saved", records=len(saved["records"]), published=timestamp(payload["published_at"]))
    if outside_slot:
        raise ValueError("PDF publication falls outside the slot")
    return {"status": "missing"}


def backfill(con, start, end, *, include_player_dates=False, report_hour=16):
    days = {date.fromisoformat(s) for s in schedule().Date}
    if include_player_dates:
        # Older seasons and playoffs may not have a local UTC schedule.
        # Finding a report alone does not establish the tip time for replay.
        dates = con.execute("""SELECT DISTINCT GAME_DATE FROM player_game_logs
            JOIN player_game_finals USING (GAME_ID)
            WHERE SOURCE='nba' AND GAME_DATE BETWEEN ? AND ?""", (start.isoformat(), end.isoformat()))
        days.update(date.fromisoformat(day) for day, in dates)
    days = sorted(days, reverse=True)
    days = [day for day in days if start <= day <= end]
    if not days:
        raise ValueError("No dates in the local schedule")
    for day in days:
        try:
            result = recover(con, day, report_hour)
        except (nba.FeedError, ValueError) as exc:
            result = dict(status="invalid", error=str(exc))
        yield dict(day=day.isoformat(), **result)
        if result["status"] != "cached":
            sleep(.6)
