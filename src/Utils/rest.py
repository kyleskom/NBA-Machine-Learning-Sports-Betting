"""Find recent regular season appearances even when a price was missing."""
from datetime import timedelta

from src.Utils.Data_Validation import canonical_team


def recent_games(connection, day, dates, start, *, yesterday_gp=None):
    """Look only at daily snapshots strictly before day, within this season.

    Compare consecutive GP observations. In the playoffs regular-season GP is
    frozen, so the recorded final-game history remains the fallback.
    """
    latest = {}
    # Live forecasts may have fetched yesterday without writing it to SQLite.
    previous = yesterday_gp
    for offset in range(2 if previous is not None else 1, 9):
        when = day - timedelta(days=offset)
        if when < start or when.isoformat() not in dates:
            break
        cursor = connection.execute(f'SELECT * FROM "{when.isoformat()}" LIMIT 0')
        if "GP" not in {field[0] for field in cursor.description}:
            break
        rows = connection.execute(f'SELECT TEAM_NAME,GP FROM "{when.isoformat()}"')
        counts = {canonical_team(name): gp for name, gp in rows}
        if previous is not None:
            for name, gp in previous.items():
                if gp == counts.get(name, 0) + 1:
                    latest.setdefault(name, offset - 1)
        previous = counts
    return latest
