"""Compare prior five-player units with the projected pregame roster."""
from collections import defaultdict, deque
import csv
from datetime import date
import gzip
from math import prod

import numpy as np
import pandas as pd

from src.Players.identity import team_id
from . import ROOT
from .train import KEY

HISTORY = ROOT / "Data/history/lineups.csv.gz"
SNAPSHOT = ROOT / "Data/history/active-units.csv.gz"
COLUMNS = ["intact_share", "intact_net_change"]


def _history(path, start):
    with gzip.open(path, "rt") as stream:
        previous = ""
        for row in csv.DictReader(stream):
            if row["date"] < previous:
                raise ValueError("Lineup archive must be chronological")
            previous = row["date"]
            if previous >= start:
                yield date.fromisoformat(previous).toordinal(), row


def _team(records, day, probability):
    # Retain only prior units. A player missing from this projection gives
    # the unit no support, without claiming that player was ruled out.
    while records and records[0][0] < day - 60:
        records.popleft()
    if not records:
        return np.zeros(2)
    weights = {}
    volume = retained = margin = weighted = 0.
    for _, unit, n, net in records:
        if unit not in weights:
            weights[unit] = prod(probability.get(pid, 0.) for pid in unit)
        weight = weights[unit]
        volume += n
        retained += weight * n
        margin += net
        weighted += weight * net
    # Two sides per estimated possession. Shrink the change toward the
    # unfiltered team scoring rate with 200 possessions of prior support.
    share = retained / volume
    return np.array([share, 100 * (weighted - share * margin) / (200 + retained / 2)])


def build(rows, players, path=HISTORY):
    """Weight each historical unit by its five projected participation probabilities."""
    if (players.duplicated(["Date", "team", "pid"]).any()
            or not players.play_probability.between(0, 1).all()):
        raise ValueError("Invalid pregame player forecast")
    projections = defaultdict(dict)
    for r in players.itertuples():
        projections[r.Date, r.team][r.pid] = r.play_probability
    days = pd.to_datetime(rows.Date).dt.date
    feed = _history(path, date.fromordinal(days.min().toordinal() - 60).isoformat())
    upcoming = next(feed, None)
    teams = defaultdict(deque)
    result = np.zeros((len(rows), 2))
    for i in np.argsort(days.to_numpy(), kind="stable"):
        day = days.iloc[i].toordinal()
        while upcoming and upcoming[0] < day:
            played, event = upcoming
            offense = event["offense"]
            defense = event["away"] if offense == event["home"] else event["home"]
            n, pts = int(event["possessions"]), int(event["points"])
            teams[int(offense)].append((played, tuple(event["attackers"].split()), n, pts))
            teams[int(defense)].append((played, tuple(event["defenders"].split()), n, -pts))
            upcoming = next(feed, None)
        for side, sign in (("Home", 1), ("Away", -1)):
            team = team_id(rows[side].iloc[i])
            p = projections.get((rows.Date.iloc[i], team))
            if not p:
                raise ValueError("Missing pregame roster")
            result[i] += sign * _team(teams[team], day, p)
    return pd.DataFrame(result, columns=COLUMNS, index=rows.index)


def load(rows, path=SNAPSHOT):
    data = pd.read_csv(path, float_precision="round_trip")
    if not rows[KEY].equals(data[KEY]) or not np.isfinite(data[COLUMNS]).all().all():
        raise ValueError("Pregame unit snapshot does not match the game archive")
    return data[COLUMNS]


def main():
    from . import dynamic_availability, research
    rows, _ = research.frozen()
    players = dynamic_availability.build_distributions(rows)
    result = rows[KEY].join(build(rows, players))
    result.to_csv(SNAPSHOT, index=False, compression={"method": "gzip", "mtime": 0})
    print(SNAPSHOT, len(result))


if __name__ == "__main__":
    main()
