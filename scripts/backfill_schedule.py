"""Recover missing tip times by matching NBA schedules to verified final game IDs."""
import argparse
from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.forecast import EASTERN, ROOT
from src.Players.archive import schedule
from src.Players.http import get_json
from src.Players.identity import team_id, team_name
from src.Players.store import DB_PATH
from src.Utils.tools import data_headers


def matched(document, season, finals):
    league = document["leagueSchedule"]
    if league["seasonYear"] != season or league["leagueId"] != "00":
        raise ValueError("Mismatched NBA schedule")
    for slate in league["gameDates"]:
        for game in slate["games"]:
            gid = "nba:" + game["gameId"]
            if gid not in finals or game["gameStatus"] != 3:
                continue
            tip = datetime.fromisoformat(game["gameDateTimeUTC"])
            if tip.utcoffset() is None:
                raise ValueError("Missing UTC offset")
            day = tip.astimezone(EASTERN).date().isoformat()
            home, away = (int(game[side + "Team"]["teamId"]) for side in ("home", "away"))
            if finals[gid] == (day, home, away):
                yield dict(game_id=gid, Date=day, tip=tip.isoformat(), Home=team_name(home), Away=team_name(away))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "Data/nba-history-UTC.csv")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        games = con.execute("""SELECT DISTINCT SEASON,GAME_ID,GAME_DATE,TEAM_ID,OPPONENT_TEAM_ID
            FROM player_game_logs JOIN player_game_finals USING (game_id)
            WHERE SOURCE='nba' AND HOME_AWAY='HOME' ORDER BY SEASON DESC""").fetchall()
    base = schedule(include_history=False)
    known = {(r.Date, team_id(r.Home), team_id(r.Away)) for r in base.itertuples()
             if "To be announced" not in (r.Home, r.Away)}
    result = []
    for season in dict.fromkeys(row[0] for row in games):
        finals = {gid: (day, home, away) for s, gid, day, home, away in games
                  if s == season and (day, home, away) not in known}
        if not finals:
            continue
        doc = get_json("https://stats.nba.com/stats/scheduleleaguev2",
                       params={"LeagueID": "00", "Season": season}, headers=data_headers)
        recovered = list(matched(doc, season, finals))
        print(season, len(recovered), "of", len(finals), flush=True)
        result.extend(recovered)
        time.sleep(1)
    frame = pd.DataFrame(result)
    if args.out.exists():
        frame = pd.concat([pd.read_csv(args.out), frame], ignore_index=True).drop_duplicates()
    if frame.empty or frame.game_id.duplicated().any() or frame.duplicated(["Date", "Home", "Away"]).any():
        raise ValueError("Empty or conflicting schedule. Existing file retained.")
    frame.sort_values(["Date", "game_id"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
