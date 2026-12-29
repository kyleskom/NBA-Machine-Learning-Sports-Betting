"""Verify the ordered model inputs for a dataset, live slate or CSV headers."""

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.Predict.artifacts import select_model, validate_schema
from src.Utils.features import canonical_columns, check_order, feature_names, ordered_inputs
from src.training.common import DATASET_DB, MONEYLINE, TOTALS, load_dataset, prepare_frame


def model_inputs(path, family):
    if family == "xgb":
        learner = json.loads(path.read_text())["learner"]
        return int(learner["learner_model_param"]["num_feature"]), learner.get("feature_names")
    if path.suffix == ".keras" and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            layers = json.loads(archive.read("config.json"))["config"]["layers"]
        shape = layers[0]["config"]
        return (shape.get("batch_input_shape") or shape["batch_shape"])[-1], None

    from keras.models import load_model

    return load_model(str(path), compile=False).input_shape[-1], None


def load_live_frames():
    from main import load_slate

    games, frame = load_slate(None, interactive=True)
    if not games:
        raise ValueError("No games found to build inference frames.")
    return frame, frame.assign(OU=[g.total for g in games])


def load_frame_columns(path):
    # pandas would disambiguate duplicate headers before we could check them.
    with path.open(encoding="utf-8-sig", newline="") as source:
        return canonical_columns(next(csv.reader(source), []))


def check(args):
    dataset = load_dataset(args.dataset, args.database)
    live = load_live_frames() if args.use_live else None
    families = ("xgb", "nn") if args.family == "both" else (args.family,)
    for kind, target, frame_csv in (("ml", MONEYLINE, args.frame_ml), ("uo", TOTALS, args.frame_uo)):
        totals = target.totals
        if frame_csv:
            # Both runners accept the same live frame, where the line is appended.
            layout = "nn" if args.family == "both" else args.family
            check_order(load_frame_columns(frame_csv), feature_names(layout, totals))

        for family in families:
            training, _, _ = prepare_frame(dataset, target, family)
            expected = feature_names(family, totals)
            check_order(training.columns, expected)
            if live:
                ordered_inputs(live[int(totals)], family, totals)
            override = getattr(args, f"{family}_{kind}_model")
            path = override or select_model(family, totals, latest=args.latest)
            width, names = model_inputs(path, family)
            validate_schema(path, family, totals, width, names)
            print(f"{family.upper()} {kind.upper()}: {width} ordered inputs, {path}")
            if override or args.latest:
                try:
                    selected = select_model(family, totals)
                except FileNotFoundError:
                    selected = "no default artifact"
                print(f"  Runner selection: {selected}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset_2012-26", help="Training table name.")
    parser.add_argument("--database", type=Path, default=DATASET_DB, help="Path to the training database.")
    parser.add_argument("--family", choices=["xgb", "nn", "both"], default="both",
                        help="CSV headers must follow this model's order, or live order for both.")
    parser.add_argument("--frame-ml", type=Path, help="CSV with moneyline features.")
    parser.add_argument("--frame-uo", type=Path, help="CSV with totals features.")
    parser.add_argument("--use-live", action="store_true", help="Fetch today's slate and prompt for lines.")
    parser.add_argument("--latest", action="store_true", help="Scan for newest files instead of runner defaults.")
    for family in ("nn", "xgb"):
        for kind in ("ml", "uo"):
            parser.add_argument(f"--{family}-{kind}-model", type=Path, help="Override model path.")
    try:
        check(parser.parse_args(argv))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
