"""Opt-in NBA leaguegamelog ingestion. Only reconciled finals enter player history."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timezone
import hashlib
import json
import re
import sqlite3
from zoneinfo import ZoneInfo

import pandas as pd

from src.Utils.tools import data_headers
from .http import FeedError, get_json
from .identity import TEAM_NAMES, team_id
from .store import DB_PATH, LOG_COLUMNS, NUMERIC, connect, log_run, timestamp

NBA_URL = 'https://stats.nba.com/stats/leaguegamelog'
PHASE = {'Regular Season': '2', 'Playoffs': '4'}
# Team turnovers include non-player turnovers. Plus/minus is a player statistic.
TOTALS = set(NUMERIC) - {'MIN', 'TOV', 'PLUS_MINUS'}


def fetch_season(season, season_type='Regular Season', *, teams=False):
    """Use the 2026/major NBA adapter for both independent result sets."""
    payload = get_json(NBA_URL, headers=data_headers, params={
        'Counter': 1000, 'DateFrom': '', 'DateTo': '', 'Direction': 'ASC', 'LeagueID': '00',
        'PlayerOrTeam': 'T' if teams else 'P', 'Season': season,
        'SeasonType': season_type, 'Sorter': 'DATE',
    })
    required = {'GAME_ID', 'GAME_DATE', 'SEASON_ID', 'TEAM_ID', 'MATCHUP', 'MIN', 'WL'}
    required.update(TOTALS if teams else {*NUMERIC, 'PLAYER_NAME', 'PLAYER_ID'})
    sets = payload.get('resultSets') if isinstance(payload, dict) else None
    for result in sets if isinstance(sets, list) else []:
        if not isinstance(result, dict):
            continue
        headers = result.get('headers')
        if not isinstance(headers, list) or not all(isinstance(k, str) for k in headers):
            continue
        if not required.issubset(headers) or len(headers) != len(set(headers)):
            continue
        if teams and 'PLAYER_ID' in headers:
            continue
        rows = result.get('rowSet')
        if isinstance(rows, list) and rows and all(
            isinstance(row, list) and len(row) == len(headers) for row in rows
        ):
            return [dict(zip(headers, row)) for row in rows]
    kind = 'team' if teams else 'player'
    raise FeedError(f'Empty or malformed NBA {kind} game logs for {season} {season_type}')


def _integer(raw, key, minimum=0):
    value = raw[key]
    if type(value) not in (float, int) or not float(value).is_integer():
        raise ValueError(f'Invalid {key}')
    if minimum is not None and value < minimum:
        raise ValueError(f'Invalid {key}')
    return int(value)


def _flag(raw, key):
    if raw.get(key) is None:
        return None
    if raw[key] not in (0, 1):
        raise ValueError(f'Invalid {key}')
    return int(raw[key])


def _check_final(game, players, teams, season, phase, fetched):
    """Both teams must agree on the matchup, date and duration of the final."""
    season_id = PHASE[phase] + season[:4]
    if not re.fullmatch(f'00{PHASE[phase]}{season[2:4]}[0-9]{{5}}', game):
        raise ValueError('Invalid game ID or season')
    if len(teams) != 2 or len({team_id(_integer(t, 'TEAM_ID')) for t in teams}) != 2:
        raise ValueError('Expected two distinct NBA teams')
    day = date.fromisoformat(teams[0]['GAME_DATE'])
    if (day.year not in (int(season[:4]), int(season[:4]) + 1)
            or day > fetched.astimezone(ZoneInfo('America/New_York')).date()):
        raise ValueError('Future or out-of-season game')
    if any(team['WL'] not in ('W', 'L') for team in teams):
        raise ValueError('Missing final result')
    minutes = _integer(teams[0], 'MIN', 240)
    overtime, remainder = divmod(minutes - 240, 25)
    if remainder or _integer(teams[1], 'MIN') != minutes:
        raise ValueError('Invalid regulation/overtime minutes')

    sides = {}
    for team, opponent in (teams, teams[::-1]):
        tid, opp = team_id(team['TEAM_ID']), team_id(opponent['TEAM_ID'])
        left, sep, right = team['MATCHUP'].split()
        if team_id(left) != tid or team_id(right) != opp or sep not in ('vs.', '@'):
            raise ValueError('Inconsistent team matchup')
        margin = _integer(team, 'PTS') - _integer(opponent, 'PTS')
        if not margin or team['WL'] != ('W' if margin > 0 else 'L'):
            raise ValueError('Missing or inconsistent final result')
        sides[tid] = (opp, 'HOME' if sep == 'vs.' else 'AWAY', team)
    if {side[1] for side in sides.values()} != {'HOME', 'AWAY'}:
        raise ValueError('Inconsistent home/away sides')
    for raw in teams + players:
        if raw['GAME_DATE'] != day.isoformat() or str(raw['SEASON_ID']) != season_id:
            raise ValueError('Game date or season mismatch')

    return day, minutes, overtime, sides


def _validate_game(game, players, teams, season, phase, fetched):
    """Reconcile player identities, rotation and totals with independent team logs."""
    day, minutes, overtime, sides = _check_final(game, players, teams, season, phase, fetched)
    rows = []
    seen = set()
    for raw in players:
        tid = team_id(_integer(raw, 'TEAM_ID'))
        pid = _integer(raw, 'PLAYER_ID', 1)
        if pid in seen or not isinstance(raw['PLAYER_NAME'], str) or not raw['PLAYER_NAME'].strip():
            raise ValueError('Duplicate player or missing name')
        seen.add(pid)
        if tid not in sides:
            raise ValueError('Player on unmatched team')
        opp, location, team = sides[tid]
        if raw['MATCHUP'] != team['MATCHUP'] or raw['WL'] != team['WL']:
            raise ValueError('Player matchup or final result mismatch')
        stats = {k: _integer(raw, k, None if k == 'PLUS_MINUS' else 0) for k in NUMERIC}
        if stats['MIN'] > minutes // 5 or stats['REB'] != stats['OREB'] + stats['DREB']:
            raise ValueError('Invalid player minutes or rebounds')
        if (stats['PTS'] != 2 * stats['FGM'] + stats['FG3M'] + stats['FTM']
                or stats['FTM'] > stats['FTA'] or stats['FG3M'] > stats['FG3A']
                or not 0 <= stats['FGM'] - stats['FG3M'] <= stats['FGA'] - stats['FG3A']):
            raise ValueError('Invalid player scoring or shooting')
        starter, dnp = _flag(raw, 'STARTER'), _flag(raw, 'DID_NOT_PLAY')
        if dnp and (starter or any(stats.values())):
            raise ValueError('DNP conflicts with participation')
        if any(raw.get(k) is not None and not isinstance(raw[k], str)
               for k in ('DNP_REASON', 'POSITION')):
            raise ValueError('Invalid DNP reason or position')
        rows.append(dict(
            GAME_ID=f'nba:{game}', PLAYER_ID=f'nba:{pid}', PLAYER_NAME=raw['PLAYER_NAME'].strip(),
            TEAM_ID=tid, TEAM_NAME=TEAM_NAMES[tid], GAME_DATE=day.isoformat(), GAME_DATETIME='',
            OPPONENT_TEAM_ID=opp, HOME_AWAY=location, SEASON=season, SEASON_TYPE=phase,
            STARTER=starter, DID_NOT_PLAY=dnp, DNP_REASON=raw.get('DNP_REASON'),
            POSITION=raw.get('POSITION'), MIN_IMPUTED=0, IDENTITY_RECOVERED=0, MIN_SCALE=1,
            SOURCE='nba', RAW_JSON='{}', **stats,
        ))
    for tid, (_, _, team) in sides.items():
        squad = [r for r in rows if r['TEAM_ID'] == tid]
        # LeagueGameLog rounds each player's minutes to the nearest whole minute.
        active = [r for r in squad if not r['DID_NOT_PLAY']]
        if len(active) < 5 or abs(sum(r['MIN'] for r in active) - minutes) > len(active) / 2:
            raise ValueError('Unreconciled player minutes')
        starts = [r['STARTER'] for r in squad]
        if any(s is not None for s in starts) and (None in starts or sum(starts) != 5):
            raise ValueError('Incomplete or invalid starter count')
        for key in sorted(TOTALS):
            if sum(r[key] for r in squad) != _integer(team, key):
                raise ValueError(f'Unreconciled {key}')
    return sorted(rows, key=lambda row: row['PLAYER_ID']), overtime


def ingest_season(con, season, season_type='Regular Season'):
    """Append first verified observations, preserving earlier decisions on refresh."""
    if (not re.fullmatch(r'[0-9]{4}-[0-9]{2}', season)
            or int(season[5:]) != (int(season[:4]) + 1) % 100 or season_type not in PHASE):
        raise ValueError('Expected NBA season YYYY-YY and Regular Season or Playoffs')
    scope = f'{season}/{season_type}'
    games = defaultdict(lambda: ([], []))
    try:
        for index in (0, 1):
            for raw in fetch_season(season, season_type, teams=bool(index)):
                games[str(raw['GAME_ID'])][index].append(raw)
    except FeedError as exc:
        log_run(con, timestamp(datetime.now(timezone.utc)), 'nba', scope, False, error=str(exc))
        raise

    fetched = datetime.now(timezone.utc)
    received = timestamp(fetched)
    counts = dict(new_games=0, unchanged=0, quarantined=0, new_player_games=0,
                  unknown_starts=0, unknown_dnp=0, unknown_positions=0)
    columns = ','.join(LOG_COLUMNS)
    params = ','.join('?' for _ in LOG_COLUMNS)
    insert = f'INSERT INTO player_game_logs ({columns}) VALUES ({params})'
    with con:
        for game, (players, teams) in games.items():
            try:
                rows, overtime = _validate_game(game, players, teams, season, season_type, fetched)
                digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                previous = con.execute('SELECT fingerprint FROM player_game_finals WHERE game_id=?',
                                       (rows[0]['GAME_ID'],)).fetchone()
                if previous:
                    if previous[0] != digest:
                        raise ValueError('Conflicting revision to a verified final')
                    counts['unchanged'] += 1
                    continue
            except (ValueError, TypeError, AttributeError, OverflowError) as exc:
                con.execute('INSERT INTO player_game_quarantine VALUES (?,?,?,?,?)',
                            (received, scope, game, str(exc), json.dumps([players, teams])))
                counts['quarantined'] += 1
                continue
            con.execute('INSERT INTO player_game_finals VALUES (?,?,?)',
                        (rows[0]['GAME_ID'], overtime, digest))
            # Preserve source evidence separately from the normalized fingerprint.
            # Ordering and unused feed fields need not match on later refreshes.
            originals = {f"nba:{int(p['PLAYER_ID'])}": p for p in players}
            for row in rows:
                row['FETCHED_AT'] = received
                row['RAW_JSON'] = json.dumps(originals[row['PLAYER_ID']], sort_keys=True)
                counts['unknown_starts'] += row['STARTER'] is None
                counts['unknown_dnp'] += row['DID_NOT_PLAY'] is None
                counts['unknown_positions'] += not row['POSITION']
            con.executemany(insert, ([r[k] for k in LOG_COLUMNS] for r in rows))
            counts['new_games'] += 1
            counts['new_player_games'] += len(rows)
    failures = counts['quarantined']
    log_run(con, received, 'nba', scope, not failures, counts['new_player_games'],
            f'{failures} games quarantined' if failures else None)
    return counts


def history_before(con, game_date, decision_at, tip_at):
    """Prior-date NBA finals received before the decision. No backdated snapshots."""
    decision, tip = timestamp(decision_at), timestamp(tip_at)
    if decision >= tip:
        raise ValueError('Decision must precede tip')
    day = date.fromisoformat(str(game_date))
    if datetime.fromisoformat(tip).astimezone(ZoneInfo('America/New_York')).date() != day:
        raise ValueError('Game date must match Eastern tip date')
    return pd.read_sql_query("""
        SELECT l.*, f.overtimes AS OVERTIMES FROM player_game_logs l
        JOIN player_game_finals f USING (game_id)
        WHERE l.SOURCE='nba' AND l.GAME_DATE < ? AND l.FETCHED_AT < ?
        ORDER BY l.GAME_DATE, l.GAME_ID, l.PLAYER_ID
    """, con, params=(day.isoformat(), decision))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season', required=True, help='e.g. 2025-26')
    parser.add_argument('--season-type', choices=PHASE, default='Regular Season')
    parser.add_argument('--db', default=DB_PATH)
    args = parser.parse_args()
    try:
        with closing(connect(args.db)) as con:
            result = ingest_season(con, args.season, args.season_type)
    except (FeedError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result))
    return int(bool(result['quarantined']))


if __name__ == '__main__':
    raise SystemExit(main())
