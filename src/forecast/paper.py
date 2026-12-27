"""Log the first observation per book/game/model and settle at the recorded price."""
import sqlite3
from datetime import datetime, timezone

from src.Utils.Data_Validation import canonical_team, quote_identifier, selected_odds_tables, table_names
from . import ODDS, EASTERN
from .train import profit

LEDGER = ODDS.parent / "paper.sqlite"


def initialize(con):
    con.execute("""CREATE TABLE IF NOT EXISTS paper (
        day TEXT, home TEXT, away TEXT, book TEXT, model TEXT,
        tip TEXT, observed TEXT, home_odds REAL, away_odds REAL, home_probability REAL,
        total REAL, over_probability REAL, side TEXT, result REAL,
        PRIMARY KEY(day, home, away, book, model))""")


def record(rows, path=LEDGER):
    with sqlite3.connect(path) as con:
        initialize(con)
        now = datetime.now(timezone.utc)
        for row in rows:
            tip = datetime.fromisoformat(row["tip"])
            observed = datetime.fromisoformat(row["observed"])
            if not observed <= now < tip or (now - observed).total_seconds() > 120:
                raise ValueError("Cannot record a stale or started event")
            # Older ledgers may already contain a mixed-case book. Keep their
            # first observation without rewriting any historical row.
            con.execute("""INSERT INTO paper
                SELECT :day,:home,:away,:book,:model,:tip,:observed,:home_odds,:away_odds,
                       :home_probability,:total,:over_probability,:paper_side,NULL
                WHERE NOT EXISTS (SELECT 1 FROM paper WHERE day=:day AND home=:home AND away=:away
                                  AND book=:book COLLATE NOCASE AND model=:model)""",
                        dict(row, book=row["book"].lower(), day=tip.astimezone(EASTERN).date().isoformat()))
        return con.total_changes


def settle(path=LEDGER, odds=ODDS):
    with sqlite3.connect(path) as con, sqlite3.connect(odds.as_uri() + "?mode=ro", uri=True) as source:
        initialize(con)
        pending = con.execute("SELECT rowid,day,home,away,side,home_odds,away_odds "
                              "FROM paper WHERE result IS NULL").fetchall()
        finals = {}
        for table in selected_odds_tables(table_names(source)):
            query = f"SELECT Date,Home,Away,Win_Margin FROM {quote_identifier(table)} " \
                    "WHERE Points BETWEEN 120 AND 400 AND Win_Margin != 0"
            for day, home, away, margin in source.execute(query):
                key = day, canonical_team(home), canonical_team(away)
                if key in finals:
                    raise ValueError(f"Ambiguous result for {key}")
                finals[key] = margin > 0
        for rowid, day, home, away, side, hp, ap in pending:
            key = day, home, away
            if key in finals:
                units = profit(side, finals[key], hp, ap)
                con.execute("UPDATE paper SET result=? WHERE rowid=? AND result IS NULL", (units, rowid))
        return con.execute("SELECT COUNT(*), COALESCE(SUM(result),0) FROM paper "
                           "WHERE result IS NOT NULL AND side != 'pass'").fetchone()
