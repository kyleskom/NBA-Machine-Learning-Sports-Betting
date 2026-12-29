"""Compatibility command. Implementation lives in src.processing.rest."""

from importlib.util import find_spec

if find_spec("src") is None:
    import _bootstrap

from src.processing.rest import (
    DB_PATH, DEFAULT_DATASETS, add_days_rest_to_dataset, clamp_days_rest, cli, get_date, main,
)


if __name__ == "__main__":
    cli()
