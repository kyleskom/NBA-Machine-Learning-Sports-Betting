"""Compatibility entry point for Logistic Regression moneyline training."""

from functools import partial
from importlib.util import find_spec

if find_spec("src") is None:
    import _training_root

from src.training import logistic
from src.training.common import MONEYLINE as TARGET, load_dataset
from src.training.logistic import (
    DATASET_DB, DEFAULT_DATASET,
    split_train_test, split_train_calib, split_time_series,
)

TARGET_COLUMN = TARGET.column
NUM_CLASSES = TARGET.classes
prepare_data = partial(logistic.prepare_data, target=TARGET)


def main(argv=None):
    return logistic.main(TARGET, argv, db=DATASET_DB)


if __name__ == "__main__":
    main()
