"""Shared input and artifact contracts for the legacy team models."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

MODELS = Path(__file__).resolve().parents[2] / "Models"
MANIFEST = Path(__file__).with_suffix(".json")
STATS = (
    "GP W L W_PCT MIN FGM FGA FG_PCT FG3M FG3A FG3_PCT FTM FTA FT_PCT "
    "OREB DREB REB AST TOV STL BLK BLKA PF PFD PTS PLUS_MINUS"
).split()
TEAM = STATS + [f"{name}_RANK" for name in STATS]
REST = ["Days-Rest-Home", "Days-Rest-Away"]


def features(family, totals):
    if family not in {"nn", "xgb", "logistic"}:
        raise ValueError(f"Unknown model family {family}")
    # XGBoost learned the line at f104, Keras appended it after both rest days.
    columns = TEAM + [f"{name}.1" for name in TEAM]
    line = ["OU"] if totals else []
    return columns + (REST + line if family == "nn" else line + REST)


def matrix(frame, family, totals):
    columns = features(family, totals)
    if frame.columns.has_duplicates:
        raise ValueError("Duplicate feature names. Suffix away columns with .1")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required model features: {sorted(missing)}")
    values = frame[columns].to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite model features")
    if family == "nn":
        # Identical row normalization for training and inference.
        values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values


def model_record(path, family, totals, calibration):
    return {
        "path": str(path.relative_to(MODELS)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "schema": f"{family}-team-v1",
        "classes": ["under", "over", "push"] if totals else ["away", "home"],
        "calibration": calibration,
    }


def selected_model(family, totals):
    key = family + ("_uo" if totals else "_ml")
    record = json.loads(MANIFEST.read_text())[key]
    path = (MODELS / record["path"]).resolve()
    if not path.is_relative_to(MODELS):
        raise ValueError("Model must be under Models/")
    expected = model_record(path, family, totals, record["calibration"])
    if record != expected:
        raise ValueError(f"Incompatible model or checksum for {key}")
    return path, record["calibration"]


def calibrate(probs, calibration):
    """Replay a prefit sklearn sigmoid/isotonic map without unpickling any model."""
    if calibration == "none":
        return probs
    scores = probs[:, 1:] if probs.shape[1] == 2 else probs
    mapped = []
    for column, parameters in zip(scores.T.astype(float), calibration, strict=True):
        if "a" in parameters:
            mapped.append(expit(-parameters["a"] * column - parameters["b"]))
        else:
            mapped.append(np.interp(column, parameters["x"], parameters["y"]))
    if len(mapped) == 1:
        return np.column_stack([1 - mapped[0], mapped[0]])
    result = np.column_stack(mapped)
    sums = result.sum(axis=1, keepdims=True)
    return np.divide(result, sums, out=np.full_like(result, 1 / len(mapped)), where=sums != 0)
