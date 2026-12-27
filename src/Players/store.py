"""Transactional player histories and immutable report snapshots."""
import json
import sqlite3
import hashlib
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / 'Data' / 'player_observations.sqlite'
NUMERIC = ['MIN','PTS','REB','AST','FGM','FGA','FG3M','FG3A','FTM','FTA','OREB','DREB','TOV','STL','BLK','PF','PLUS_MINUS']
DETAILS = ['GAME_DATETIME','OPPONENT_TEAM_ID','HOME_AWAY','STARTER','DID_NOT_PLAY',
           'DNP_REASON','POSITION','MIN_IMPUTED','IDENTITY_RECOVERED','MIN_SCALE']
LOG_COLUMNS = ['GAME_ID','PLAYER_ID','TEAM_ID','TEAM_NAME','PLAYER_NAME','GAME_DATE','SEASON','SEASON_TYPE'] + DETAILS + NUMERIC + ['SOURCE','FETCHED_AT','RAW_JSON']


def game_fingerprint(rows):
    """Hash normalized players in PLAYER_ID order, independently of receipt metadata."""
    normalized = []
    for row in rows:
        # SQLite stores integral box scores and MIN_SCALE in REAL columns.
        # Reproduce ingestion's integer JSON without rounding edited values.
        player = {key: int(value) if isinstance(value, float) and value.is_integer() else value
                  for key, value in row.items() if key not in ('FETCHED_AT', 'RAW_JSON')}
        player['RAW_JSON'] = '{}'
        normalized.append(player)
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


def timestamp(value: datetime | str) -> str:
    """Timezone-aware and fixed width for chronological SQLite comparisons."""
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(dt, datetime) or dt.utcoffset() is None:
        raise ValueError("Timestamps must include a timezone")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def initialize(con):
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if ("player_game_logs" in tables and "player_game_finals" not in tables) or (
        "player_report_snapshots" in tables and "effective_at" not in {
            row[1] for row in con.execute("PRAGMA table_info(player_report_snapshots)")
        }
    ):
        raise ValueError("Legacy player archive is unsupported. Select a fresh observations database.")
    con.execute('PRAGMA foreign_keys=ON')
    con.execute('''CREATE TABLE IF NOT EXISTS player_game_logs (
        GAME_ID TEXT NOT NULL, PLAYER_ID TEXT NOT NULL, TEAM_ID INTEGER NOT NULL,
        TEAM_NAME TEXT NOT NULL, PLAYER_NAME TEXT NOT NULL, GAME_DATE TEXT NOT NULL,
        SEASON TEXT NOT NULL, SEASON_TYPE TEXT NOT NULL,
        GAME_DATETIME TEXT NOT NULL DEFAULT '', OPPONENT_TEAM_ID INTEGER NOT NULL DEFAULT 0,
        HOME_AWAY TEXT NOT NULL DEFAULT '', STARTER INTEGER,
        DID_NOT_PLAY INTEGER, DNP_REASON TEXT,
        POSITION TEXT, MIN_IMPUTED INTEGER NOT NULL DEFAULT 0,
        IDENTITY_RECOVERED INTEGER NOT NULL DEFAULT 0, MIN_SCALE REAL NOT NULL DEFAULT 1,
        ''' + ','.join(f'"{c}" REAL NOT NULL' for c in NUMERIC) + ''',
        SOURCE TEXT NOT NULL, FETCHED_AT TEXT NOT NULL, RAW_JSON TEXT NOT NULL,
        PRIMARY KEY (GAME_ID, PLAYER_ID))''')
    con.execute('CREATE INDEX IF NOT EXISTS player_logs_date ON player_game_logs(GAME_DATE,TEAM_ID)')
    con.execute('''CREATE TABLE IF NOT EXISTS player_game_finals (
        game_id TEXT PRIMARY KEY, overtimes INTEGER NOT NULL, fingerprint TEXT NOT NULL)''')
    con.execute('''CREATE TABLE IF NOT EXISTS player_game_quarantine (
        fetched_at TEXT NOT NULL, scope TEXT NOT NULL, game_id TEXT NOT NULL,
        error TEXT NOT NULL, payload TEXT NOT NULL)''')
    con.execute('''CREATE TABLE IF NOT EXISTS player_report_artifacts (
        content_sha256 TEXT PRIMARY KEY, content BLOB NOT NULL)''')
    con.execute('''CREATE TABLE IF NOT EXISTS player_report_snapshots (
        snapshot_id TEXT PRIMARY KEY, kind TEXT NOT NULL, game_date TEXT NOT NULL,
        published_at TEXT, fetched_at TEXT NOT NULL, effective_at TEXT NOT NULL,
        source TEXT NOT NULL, complete_teams TEXT NOT NULL, records TEXT NOT NULL,
        source_url TEXT NOT NULL, parser_version TEXT NOT NULL,
        content_sha256 TEXT NOT NULL REFERENCES player_report_artifacts(content_sha256))''')
    con.execute('CREATE INDEX IF NOT EXISTS player_reports_time ON player_report_snapshots(game_date,effective_at)')
    con.execute('''CREATE TABLE IF NOT EXISTS player_ingest_runs (
        id INTEGER PRIMARY KEY, fetched_at TEXT NOT NULL, source TEXT NOT NULL,
        scope TEXT NOT NULL, success INTEGER NOT NULL, records INTEGER NOT NULL, error TEXT)''')


def connect(path=DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        initialize(con)
    except Exception:
        con.close()
        raise
    return con


def save_snapshot(con, snapshot, artifact):
    """Share identical source bytes across revisions and lineup/roster views."""
    content = artifact['content']
    digest = hashlib.sha256(content).hexdigest()
    row = {
        **snapshot, 'content_sha256': digest,
        'source_url': artifact['source_url'], 'parser_version': artifact['parser_version'],
        'complete_teams': json.dumps(snapshot['complete_teams']),
        'records': json.dumps(snapshot['records'], sort_keys=True),
    }
    row['snapshot_id'] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    with con:
        con.execute('INSERT OR IGNORE INTO player_report_artifacts VALUES (?,?)', (digest, content))
        con.execute("""
            INSERT INTO player_report_snapshots VALUES (
                :snapshot_id, :kind, :game_date, :published_at, :fetched_at, :effective_at,
                :source, :complete_teams, :records, :source_url, :parser_version, :content_sha256)
            ON CONFLICT(snapshot_id) DO NOTHING""", row)
    return row['snapshot_id']


def log_run(con, now, source, scope, success, count=0, error=None):
    with con:
        con.execute('INSERT INTO player_ingest_runs(fetched_at,source,scope,success,records,error) VALUES (?,?,?,?,?,?)',
                    (now, source, scope, int(success), count, error))
