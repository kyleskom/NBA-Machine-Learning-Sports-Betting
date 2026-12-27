"""Check shipped team-model inputs and optionally validate a CSV or SQLite table."""
import argparse
import json
import sqlite3
import sys
import zipfile
from contextlib import closing
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.Utils.legacy_models import features, matrix, selected_model


def input_width(path, family):
    if family == "xgb":
        learner = json.loads(path.read_text())["learner"]
        return int(learner["learner_model_param"]["num_feature"])
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
    return config["config"]["layers"][0]["config"]["batch_input_shape"][-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="Training table to validate, e.g. dataset_pregame")
    parser.add_argument("--frame-ml", help="CSV with named moneyline inputs")
    parser.add_argument("--frame-uo", help="CSV with named totals inputs including OU")
    for family in ("xgb", "nn"):
        for task in ("ml", "uo"):
            parser.add_argument(f"--{family}-{task}-model", type=Path)
    args = parser.parse_args()

    training = None
    if args.dataset:
        db = ROOT / "Data" / "dataset.sqlite"
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
            table = args.dataset.replace('"', '""')
            training = pd.read_sql_query(f'SELECT * FROM "{table}"', connection)
        if training.empty:
            raise ValueError("No games in selected dataset")

    for task, csv in (("ml", args.frame_ml), ("uo", args.frame_uo)):
        totals = task == "uo"
        frame = pd.read_csv(csv) if csv else None
        for family in ("xgb", "nn"):
            path = getattr(args, f"{family}_{task}_model") or selected_model(family, totals)[0]
            width = input_width(path, family)
            if width != len(features(family, totals)):
                raise ValueError(f"Unexpected {width} inputs for {path}")
            for data in (training, frame):
                if data is not None:
                    matrix(data, family, totals)
            print(f"{family} {task}: {width} inputs OK ({path.name})")


if __name__ == "__main__":
    main()
