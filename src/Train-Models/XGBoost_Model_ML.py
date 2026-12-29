"""Compatibility entry point for XGBoost Model moneyline training."""

from functools import partial
from importlib.util import find_spec

if find_spec("src") is None:
    import _training_root

from src.training import xgb
from src.training.common import MONEYLINE as TARGET, load_dataset
from src.training.xgb import (
    DATASET_DB, DEFAULT_DATASET,
    MODEL_DIR, BoosterWrapper, compute_sample_weights, format_param,
    split_train_test, split_train_calib, train_model, walk_forward_cv_loss,
)

TARGET_COLUMN = TARGET.column
NUM_CLASSES = TARGET.classes
prepare_data = partial(xgb.prepare_data, target=TARGET)
sample_params = partial(xgb.sample_params, target=TARGET)


def main(argv=None):
    return xgb.main(TARGET, argv, db=DATASET_DB, model_dir=MODEL_DIR)


if __name__ == "__main__":
    main()
