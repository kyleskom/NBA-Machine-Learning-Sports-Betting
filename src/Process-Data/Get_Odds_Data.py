"""Compatibility command. Implementation lives in src.processing.odds."""

from importlib.util import find_spec

if find_spec("src") is None:
    import _bootstrap

from src.processing.odds import (
    DB_PATH, append_game_rows, backfill_season, cli, collect_odds_for_dates,
    fetch_scoreboard, get_existing_dates, get_existing_games_by_date, get_teams_last_played,
    iter_dates, load_config, main, parse_date_value, select_current_season, table_exists,
)


if __name__ == "__main__":
    cli()
