"""Compatibility command. Implementation lives in src.processing.rest."""

if __name__ == "__main__" and not __package__:
    import _bootstrap

from src.processing.rest import (
    DB_PATH, DEFAULT_DATASETS, add_days_rest_to_dataset, clamp_days_rest, cli, get_date, main,
)


if __name__ == "__main__":
    cli()
