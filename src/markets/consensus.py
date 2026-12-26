"""Stage the 2026/major consensus archive separately from book prices and live receipts."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3

import pandas as pd

from src.Players.http import get_bytes
from src.Players.identity import team_id
from src.Players.store import DB_PATH
from src.Utils.Data_Validation import read_table, select_odds_table
from src.forecast import ODDS, ROOT

# Source and attribution from 2026/major src/Process-Data/Import_Consensus_Odds.py.
SOURCE_URL = ("https://huggingface.co/datasets/minmaxxxer/nba-odds-2026-27/"
              "resolve/main/nba_2026_27_odds.csv")
STAGING = ROOT / "Data/Backtests/odds-staging"
KEY = ["Date", "home_id", "away_id"]
FIELDS = ["date_et", "home_team", "away_team", "home_score", "away_score",
          "open_home_win_prob", "close_home_win_prob", "open_spread_home",
          "close_spread_home", "open_total", "close_total"]


def verified(frame, players=DB_PATH, odds=ODDS):
    """Require exact official home and away finals. Never reconstruct payout odds."""
    if (frame.empty or not frame.season.eq("2026-27").all()
            or not frame.season_type.eq("regular").all()):
        raise ValueError("Expected the 2026-27 regular season")
    data = frame[FIELDS].copy()
    data["Date"] = data.date_et
    for side in ("home", "away"):
        data[side + "_id"] = data[side + "_team"].map(team_id)
    if data.duplicated(KEY).any():
        raise ValueError("Duplicate consensus game")
    for label in ("open", "close"):
        if not (data[label + "_home_win_prob"].between(0, 1, inclusive="neither")
                & data[label + "_spread_home"].abs().le(50)
                & data[label + "_total"].between(120, 350)).all():
            raise ValueError("Invalid consensus line")
    with closing(sqlite3.connect(players.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        finals = pd.read_sql_query("""
            SELECT GAME_ID AS nba_game_id, GAME_DATE AS Date,
                MAX(CASE WHEN HOME_AWAY='HOME' THEN TEAM_ID END) AS home_id,
                MAX(CASE WHEN HOME_AWAY='AWAY' THEN TEAM_ID END) AS away_id,
                SUM(CASE WHEN HOME_AWAY='HOME' THEN PTS END) AS home_score,
                SUM(CASE WHEN HOME_AWAY='AWAY' THEN PTS END) AS away_score
            FROM player_game_logs JOIN player_game_finals USING (game_id)
            WHERE SOURCE='nba' AND SEASON='2026-27' GROUP BY GAME_ID, GAME_DATE""", con)
    matched = data.merge(finals, on=KEY + ["home_score", "away_score"], validate="one_to_one")
    with closing(sqlite3.connect(odds.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        table = select_odds_table(con, "2026-27")
        priced = set()
        if table:
            archived = read_table(con, table).dropna(subset=["ML_Home", "ML_Away"])
            priced = {(r.Date, team_id(r.Home), team_id(r.Away)) for r in archived.itertuples()}
    matched["archived_prices"] = [key in priced for key in matched[KEY].itertuples(index=False, name=None)]
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use an existing source CSV offline")
    args = parser.parse_args()
    raw = args.csv.read_bytes() if args.csv else get_bytes(SOURCE_URL, timeout=45)[0]
    frame = pd.read_csv(BytesIO(raw))
    result = verified(frame)
    if result.empty:
        parser.error("No exact matches. Backfill NBA player logs first.")
    metadata = dict(source_url=SOURCE_URL, license="CC-BY-4.0",
                    attribution="minmaxxxer, NBA 2026-27 Odds and Results",
                    staged_at=datetime.now(timezone.utc).isoformat(), sha256=sha256(raw).hexdigest(),
                    source_rows=len(frame), verified=len(result), excluded=len(frame) - len(result),
                    without_book_prices=int((~result.archived_prices).sum()),
                    usage="Untimed consensus summaries. Exclude from decision inputs, CLV and returns.")
    STAGING.mkdir(parents=True, exist_ok=True)
    (STAGING / (metadata["sha256"] + ".csv")).write_bytes(raw)
    path = STAGING / "verified-consensus.csv"
    result.to_csv(path, index=False)
    info = json.dumps(metadata, indent=2)
    path.with_suffix(".source.json").write_text(info + "\n")
    print(info, path, sep="\n")


if __name__ == "__main__":
    main()
