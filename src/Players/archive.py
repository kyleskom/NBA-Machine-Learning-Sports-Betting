"""NBA historical report slots and the local regular-season UTC schedules."""
from datetime import date, datetime, time, timedelta
from time import sleep

import pandas as pd

from src.forecast import ROOT
from . import nba_reports as nba
from .reports import import_report
from .store import timestamp

OLD_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{:%Y-%m-%d_%I%p}.pdf"


def schedule(root=ROOT / "Data"):
    parts = []
    for file in sorted(root.glob("nba-????-UTC.csv")):
        data = pd.read_csv(file, usecols=["Date", "Home Team", "Away Team"])
        tips = pd.to_datetime(data.Date, format="%d/%m/%Y %H:%M", utc=True)
        parts.append(pd.DataFrame(dict(Date=tips.dt.tz_convert(nba.EASTERN).dt.strftime("%Y-%m-%d"),
                                       tip=tips, Home=data["Home Team"], Away=data["Away Team"])))
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def slots(day):
    # Earlier hourly filenames omit the minute although the printed time is :30.
    slot = datetime.combine(day, time(16, 30), nba.EASTERN)
    formats = (OLD_URL, nba.PDF_URL) if day.year < 2026 else (nba.PDF_URL, OLD_URL)
    return slot, [fmt.format(slot) for fmt in formats]


def recover(con, day):
    slot, urls = slots(day)
    if slot + timedelta(minutes=15) > nba.utc_now():
        raise ValueError("The archive slot has not closed yet")
    if con.execute("""SELECT 1 FROM player_report_snapshots WHERE game_date=? AND
        source='nba_official_pdf' AND kind='injuries' AND source_url IN (?,?)""",
                   (day.isoformat(), *urls)).fetchone():
        return {"status": "cached"}
    outside_slot = False
    for url in urls:
        try:
            content, _ = nba.get_bytes(url, headers=nba.HEADERS, attempts=1, timeout=12)
        except nba.FeedError as exc:
            if getattr(getattr(exc.__cause__, "response", None), "status_code", None) in (403, 404):
                continue
            raise
        fetched = nba.utc_now()
        payload = nba.parse_pdf(content, day.isoformat())
        if not payload:
            continue
        if not slot <= payload["published_at"] < slot + timedelta(minutes=15):
            outside_slot = True
            continue
        payload["_artifact"] = dict(source_url=url, content=content, parser_version=nba.PDF_PARSER_VERSION)
        saved = import_report(con, payload, "injuries", "nba_official_pdf", fetched)
        return dict(status="saved", records=len(saved["records"]), published=timestamp(payload["published_at"]))
    if outside_slot:
        raise ValueError("PDF publication falls outside the slot")
    return {"status": "missing"}


def backfill(con, start, end):
    days = sorted({date.fromisoformat(s) for s in schedule().Date}, reverse=True)
    days = [day for day in days if start <= day <= end]
    if not days:
        raise ValueError("No dates in the local schedule")
    for day in days:
        try:
            result = recover(con, day)
        except (nba.FeedError, ValueError) as exc:
            result = dict(status="invalid", error=str(exc))
        yield dict(day=day.isoformat(), **result)
        if result["status"] != "cached":
            sleep(.6)
