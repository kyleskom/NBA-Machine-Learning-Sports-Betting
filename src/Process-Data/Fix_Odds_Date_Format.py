"""Compatibility command. Implementation lives in src.processing.fix_dates."""

from importlib.util import find_spec

if find_spec("src") is None:
    import _bootstrap

from src.processing.fix_dates import (
    DB_PATH, cli, main, parse_legacy_date,
)


if __name__ == "__main__":
    cli()
