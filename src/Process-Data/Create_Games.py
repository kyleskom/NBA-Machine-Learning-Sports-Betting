"""Compatibility command. Implementation lives in src.processing.games."""

from importlib.util import find_spec

if find_spec("src") is None:
    import _bootstrap

from src.processing.games import (
    ODDS_DB_PATH, OUTPUT_DB_PATH, OUTPUT_TABLE, PREGAME_TABLE, TEAMS_DB_PATH,
    TEAM_INDEX_BY_SEASON, build_game_features, cli, fetch_team_table,
    get_team_index_map, main, normalize_date, select_odds_table, table_exists,
)


if __name__ == "__main__":
    cli()
