"""Compatibility command. Implementation lives in src.processing.stats."""

from importlib.util import find_spec

if find_spec("src") is None:
    import _bootstrap

from src.processing.stats import (
    DB_PATH, MAX_RETRIES, backfill_season, cli, fetch_data, get_table_dates,
    iter_dates, load_config, main, select_current_season,
)


if __name__ == "__main__":
    cli()
