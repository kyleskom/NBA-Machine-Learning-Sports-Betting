"""Model discovery shared by inference and the offline alignment command."""

import re

from src.paths import MODEL_DIR
from src.Utils.features import check_order, feature_names

XGB_ACCURACY = re.compile(r"XGBoost_(\d+(?:\.\d+)?)%_")
NN_ACCURACY = re.compile(r"Trained-Model-(?:ML|OU)-(\d+(?:\.\d+)?)")


def select_model(family, totals, root=MODEL_DIR, *, latest=False):
    if family == "xgb":
        kind = "UO" if totals else "ML"
        files = (root.rglob(f"XGBoost_*_{kind}*.json") if latest else
                 (root / "XGBoost_Models").glob(f"*{kind}*.json"))
        candidates = [path for path in files if path.is_file()]
    elif family == "nn":
        pattern = "Trained-Model-OU-*" if totals else "Trained-Model-ML-*"
        files = (root.rglob(pattern) if latest else
                 (path for base in (root, root / "NN_Models") for path in base.glob(pattern)))
        candidates = [p for p in files if p.is_dir() or p.suffix in {".keras", ".h5"}]
    else:
        raise ValueError(f"Unknown model family {family}")
    if not candidates:
        task = "totals" if totals else "moneyline"
        raise FileNotFoundError(f"No {family} {task} model found in {root}")

    def score(path):
        modified = path.stat().st_mtime_ns
        if latest:
            return modified
        pattern = NN_ACCURACY if family == "nn" else XGB_ACCURACY
        match = pattern.search(path.name)
        accuracy = float(match[1]) if match else 0.0
        if family == "nn":
            return (accuracy if accuracy <= 100 else 0.0, modified)
        return (modified, accuracy)

    return max(candidates, key=score)


def validate_schema(path, family, totals, width, names=None):
    expected = feature_names(family, totals)
    if names:
        check_order(names, expected)
    schema = path.with_suffix(".features.txt")
    if schema.is_file():
        check_order(schema.read_text().splitlines(), expected)
    if width != len(expected):
        raise ValueError(f"{path.name}: expected {len(expected)} features, got {width}")


def revision(*paths):
    """A replacement at the same path must invalidate the in-process cache."""
    def stamp(path):
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        return info.st_mtime_ns, info.st_size, info.st_ino

    return tuple(stamp(path) for path in paths)
