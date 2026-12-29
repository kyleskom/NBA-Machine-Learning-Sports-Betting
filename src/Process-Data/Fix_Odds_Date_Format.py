"""Compatibility command. Implementation lives in src.processing.fix_dates."""

if __name__ == "__main__" and not __package__:
    import _bootstrap

from src.processing.fix_dates import (
    DB_PATH, cli, main, parse_legacy_date,
)


if __name__ == "__main__":
    cli()
