"""Shared inclusive calendar bounds for the team and odds collectors."""
from datetime import datetime, timedelta


def iter_dates(start_date, end_date):
    while start_date <= end_date:
        yield start_date
        start_date += timedelta(days=1)


def season_bounds(season):
    return tuple(datetime.strptime(season[k], "%Y-%m-%d").date() for k in ("start_date", "end_date"))


def season_on(seasons, day):
    for key, season in seasons.items():
        start, end = season_bounds(season)
        if start <= day <= end:
            return key, season, start, end
    return None, None, None, None
