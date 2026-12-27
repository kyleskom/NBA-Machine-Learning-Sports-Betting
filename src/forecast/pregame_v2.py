"""One appearance calendar and team snapshot contract for the offline v2 candidate."""
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.Players.archive import schedule
from src.Players.identity import team_id
from src.Utils.Data_Validation import quote_identifier, selected_odds_tables, table_names
from . import EASTERN, ROOT, calendar_v2, snapshots_v2
from .train import KEY


def possible_games(data):
    """Dates can veto uncertain rest. Neither a scheduled tip nor odds prove an appearance."""
    fixtures = schedule(data)
    yield from fixtures[KEY].itertuples(index=False, name=None)
    with closing(sqlite3.connect((data / "OddsData.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        for table in selected_odds_tables(table_names(db)):
            yield from db.execute(f"SELECT Date, Home, Away FROM {quote_identifier(table)}")


def uncertain_dates(calendar, fixtures):
    played = {(game.day, team) for game in calendar.games for team in (game.home, game.away)}
    played.update((game.day, game.team) for game in calendar.neutral)
    missing = defaultdict(set)
    for day, home, away in fixtures:
        for name in (home, away):
            if name == "To be announced":
                continue
            team = team_id(name)
            if (day, team) not in played:
                missing[team].add(day)
    for gap in calendar.gaps:
        for team in gap.teams:
            if (gap.day, team) not in played:
                missing[team].add(gap.day)
    return {team: sorted(days) for team, days in missing.items()}


@dataclass(frozen=True)
class Evidence:
    calendar: calendar_v2.Calendar
    team_db: Path
    uncertain: dict
    observed: datetime | None = None

    @classmethod
    def load(cls, data=ROOT / "Data", *, observed=None):
        data = data.resolve()
        calendar = calendar_v2.load(data / "player_observations.sqlite", observed=observed)
        return cls(calendar, data / "TeamData.sqlite",
                   uncertain_dates(calendar, possible_games(data)), observed)

    def prior(self, team, day):
        previous = self.calendar.previous(team, day)
        if previous is None:
            return None, None, "no verified appearance"
        days = self.uncertain.get(team_id(team), ())
        pos = bisect_left(days, day)
        if pos and days[pos - 1] > previous.day:
            return previous.day, None, "unresolved appearance on " + days[pos - 1]
        return previous.day, self.calendar.rest(team, day), None

    def prepare(self, rows, *, labels):
        """Check both sides before constructing inputs. Only historical labels use the target final."""
        if not rows.index.is_unique or rows.empty:
            raise ValueError("Expected indexed pregame rows")
        if self.observed is not None:
            day = self.observed.astimezone(EASTERN).date().isoformat()
            if labels or not rows.Date.eq(day).all():
                raise ValueError("Receipt-time evidence is only for its Eastern pregame slate")
        snapshots = snapshots_v2.audit(rows, self.calendar, self.team_db)
        if not snapshots.index.equals(rows.index):
            raise ValueError("Snapshot evidence misaligned")
        records = []
        for day, home, away in rows[KEY].itertuples(index=False, name=None):
            entry = {}
            for side, team in (("Home", home), ("Away", away)):
                last, gap, error = self.prior(team, day)
                entry[side + "Previous"] = last
                entry["Days-Rest-" + side] = gap
                entry[side + "Gap"] = error
            if labels:
                final = self.calendar.final(home, away, day)
                if final:
                    entry.update(FinalID=final.game_id, HomePoints=final.home_points,
                                 AwayPoints=final.away_points, Stage=final.season_type)
                else:
                    entry["FinalID"] = None
            records.append(entry)
        evidence = pd.DataFrame(records, index=rows.index)
        audit = rows[KEY + ["SnapshotDate"]].join(snapshots).join(evidence)
        status = audit.snapshot_status.copy()
        for side in ("Home", "Away"):
            error = audit[side + "Gap"].dropna()
            status.loc[error.index] = side + " " + error
        if labels:
            status.loc[evidence.FinalID.isna()] = "missing verified final"
        audit["status"] = status
        result = rows.loc[status.eq("verified")].copy()
        for side in ("Home", "Away"):
            name = "Days-Rest-" + side
            if name in rows:
                audit["original_" + name] = rows[name]
            result[name] = evidence.loc[result.index, name].astype(int)
            result[side + "Previous"] = evidence.loc[result.index, side + "Previous"]
        result["snapshot_status"] = status.loc[result.index]
        if labels and not result.empty:
            for col in ("FinalID", "Stage", "HomePoints", "AwayPoints"):
                result[col] = evidence.loc[result.index, col]
            score = (result.HomePoints + result.AwayPoints).astype(int)
            margin = (result.HomePoints - result.AwayPoints).astype(int)
            result["Points"] = result["Score"] = score
            result["Win_Margin"] = margin
            result["Home-Team-Win"] = margin.gt(0).astype(int)
            result["OU-Cover"] = np.where(score == result.OU, 2, (score > result.OU).astype(int))
            for col in ("Score", "Win_Margin", "Home-Team-Win", "OU-Cover"):
                audit["original_" + col] = rows[col]
                audit[col] = result[col]
        return result, audit
