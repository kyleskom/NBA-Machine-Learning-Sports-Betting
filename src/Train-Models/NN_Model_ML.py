"""Compatibility entry point for NN Model moneyline training."""

from functools import partial
from importlib.util import find_spec

if find_spec("src") is None:
    import _training_root

from src.training import nn
from src.training.common import MONEYLINE as TARGET, load_dataset
from src.training.nn import (
    DATASET_DB, DEFAULT_DATASET,
    MODEL_DIR, sample_params, split_time_series, format_param,
)

TARGET_COLUMN = TARGET.column
NUM_CLASSES = TARGET.classes
prepare_data = partial(nn.prepare_data, target=TARGET)
build_model = partial(nn.build_model, target=TARGET)


def main(argv=None):
    return nn.main(TARGET, argv, db=DATASET_DB, model_dir=MODEL_DIR)


if __name__ == "__main__":
    main()
