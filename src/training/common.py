"""Data loading, target definitions and chronological splits shared by the trainers."""

import argparse
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.paths import DATA_DIR
from src.processing.common import identifier, open_readonly
from src.Utils.features import feature_names

DATASET_DB = DATA_DIR / "dataset.sqlite"
PREGAME_TABLE = "dataset_pregame_v1"
METADATA = [
    "index", "index.1", "TEAM_NAME", "TEAM_NAME.1", "Date", "Date.1",
    "SnapshotDate", "Score", "Home-Team-Win", "OU-Cover",
]


@dataclass(frozen=True)
class Target:
    name: str
    column: str
    classes: int

    @property
    def totals(self):
        return self.column == "OU-Cover"


MONEYLINE = Target("moneyline", "Home-Team-Win", 2)
TOTALS = Target("totals", "OU-Cover", 3)


def parser_for(description, *, dataset, trials, neural=False, model_dir=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", default=dataset, help="Dataset table name.")
    parser.add_argument("--database", type=Path, help="Use a separate training database.")
    if model_dir is not None:
        parser.add_argument("--model-dir", type=Path, default=model_dir,
                            help="Save training outputs in this directory.")
    parser.add_argument("--trials", type=int, default=trials, help="Number of parameter trials.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    if neural:
        parser.add_argument("--val-size", type=float, default=0.1, help="Validation size.")
        parser.add_argument("--test-size", type=float, default=0.1, help="Test size.")
    else:
        parser.add_argument("--splits", type=int, default=5, help="Walk-forward CV splits.")
        parser.add_argument("--calibration", default="sigmoid", choices=["sigmoid", "isotonic", "none"],
                            help="Calibration method for probabilities.")
    return parser


def load_dataset(dataset_name, db=DATASET_DB, *, fallback=None):
    """Use an optional fallback only for an omitted CLI default, never a user selection."""
    with closing(open_readonly(db)) as con:
        tables = [row[0] for row in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )]
        if dataset_name not in tables:
            message = f"Missing table {dataset_name}. Available tables: {', '.join(tables)}."
            if fallback not in tables:
                raise ValueError(message)
            print(f"{message} Using {fallback}.")
            dataset_name = fallback
        frame = pd.read_sql_query(f"SELECT * FROM {identifier(dataset_name)}", con)
    if dataset_name == PREGAME_TABLE and "SnapshotDate" not in frame:
        raise ValueError(f"{PREGAME_TABLE} requires SnapshotDate.")
    return frame


def command_data(parser, args, db, *, default=None, fallback=None):
    table = default if args.dataset is None else args.dataset
    try:
        frame = load_dataset(table, args.database or db, fallback=fallback if args.dataset is None else None)
    except ValueError as exc:
        parser.error(str(exc))
    if frame.empty:
        print(f"No rows found for dataset {table}.")
    return frame


def prepare_frame(df, target, family):
    """Keep legacy table order. Pregame data also carries a checked game-day index."""
    data = df.copy()
    pregame = "SnapshotDate" in data
    if pregame:
        if "Date" not in data:
            raise ValueError("A pregame dataset requires the game Date.")
        game_day = pd.to_datetime(data["Date"], errors="coerce").dt.normalize()
        snapshot = pd.to_datetime(data["SnapshotDate"], errors="coerce").dt.normalize()
        if not (snapshot < game_day).all():
            raise ValueError("SnapshotDate must be strictly earlier than Date for every game.")
        data["Date"] = game_day
        data = data.sort_values("Date", kind="stable")
    elif "Date" in data:
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
        data = data.sort_values("Date")

    drop = METADATA.copy()
    if family == "logistic":
        drop.extend(["TEAM_ID", "TEAM_ID.1"])
    if not target.totals or family == "nn":
        drop.append("OU")
    features = data.drop(columns=drop, errors="ignore")
    if target.totals and family == "nn":
        features["OU"] = data["OU"].to_numpy()

    if pregame:
        expected = feature_names(family, target.totals)
        if list(features.columns) != expected:
            raise ValueError(f"Unexpected pregame feature names or order for {family} {target.name}.")
        if not data[target.column].isin(range(target.classes)).all():
            raise ValueError(f"Invalid {target.name} label.")
    y = data[target.column].astype(int).to_numpy()
    return features, y, data["Date"].to_numpy() if pregame else None


def boundary(n, fraction, dates=None):
    """Preserve positional splits on legacy data and keep each pregame day intact."""
    if not n:
        raise ValueError("Empty dataset.")
    index = int(n * fraction)
    if dates is not None:
        index = int(np.searchsorted(dates, dates[index]))
        if index == 0:
            raise ValueError("Not enough distinct game days for this split.")
    return index


def split_train_test(X, y, test_size=0.1, *, dates=None):
    end = boundary(len(X), 1 - test_size, dates)
    return X[:end], y[:end], X[end:], y[end:]


def split_train_calib(X, y, calib_size=0.1, *, dates=None):
    return split_train_test(X, y, calib_size, dates=dates)


def folds(n, splits, dates=None):
    """Generate expanding windows by row, or by unique date for pregame tables."""
    splitter = TimeSeriesSplit(n_splits=splits)
    if dates is None:
        yield from splitter.split(range(n))
        return
    days = np.unique(dates)
    for _, valid in splitter.split(days):
        start = dates.searchsorted(days[valid[0]])
        stop = dates.searchsorted(days[valid[-1]], side="right")
        yield np.arange(start), np.arange(start, stop)


def format_param(value, precision=3):
    formatted = f"{value:.{precision}f}" if isinstance(value, float) else str(value)
    return formatted.replace(".", "p")


def available_path(path):
    """Never overwrite an earlier fit or reuse its calibration on a repeat run."""
    candidate = path
    run = 1
    while any(file.exists() for file in (
        candidate, candidate.with_suffix(".features.txt"), candidate.with_suffix(".medians.txt"),
        candidate.with_name(f"{candidate.stem}_calibration.pkl"),
    )):
        run += 1
        candidate = path.with_name(f"{path.stem}_run{run}{path.suffix}")
    return candidate


def save_schema(path, columns):
    """Record the actual matrix order since some model formats omit feature names."""
    path.with_suffix(".features.txt").write_text("".join(f"{col}\n" for col in columns), encoding="utf-8")
