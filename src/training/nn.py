"""Neural network random search for moneyline and totals."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.paths import MODEL_DIR
from .common import (
    DATASET_DB, available_path, boundary, command_data, format_param, parser_for,
    prepare_frame, save_schema,
)

DEFAULT_DATASET = "dataset_2012-24_new"


def normalized(frame, medians):
    import tensorflow as tf

    values = frame.fillna(medians).to_numpy(dtype=float)
    return tf.keras.utils.normalize(values, axis=1)


def prepare_data(df, *, target):
    """Compatibility helper for a standalone frame. Training fits medians after splitting."""
    X, y, _ = prepare_frame(df, target, "nn")
    X = X.replace([np.inf, -np.inf], np.nan)
    return normalized(X, X.median(numeric_only=True).fillna(0)), y


def split_time_series(X, y, val_size=0.1, test_size=0.1, *, dates=None):
    if not (0 < val_size < 1) or not (0 < test_size < 1):
        raise ValueError("val_size and test_size must be in (0, 1).")
    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size must be < 1.")
    val_start = boundary(len(X), 1 - val_size - test_size, dates)
    test_start = boundary(len(X), 1 - test_size, dates)
    if dates is not None and val_start == test_start:
        raise ValueError("Not enough distinct game days for validation and test sets.")
    return (X[:val_start], X[val_start:test_start], X[test_start:],
            y[:val_start], y[val_start:test_start], y[test_start:])


def prepare_splits(frame, target, val_size, test_size):
    X, y, dates = prepare_frame(frame, target, "nn")
    X = X.astype(float).replace([np.inf, -np.inf], np.nan)
    train, val, test, y_train, y_val, y_test = split_time_series(
        X, y, val_size, test_size, dates=dates
    )
    medians = train.median().fillna(0)
    return (
        normalized(train, medians), normalized(val, medians), normalized(test, medians),
        y_train, y_val, y_test, medians,
    )


def sample_params(rng):
    depth = int(rng.integers(2, 7))
    width = int(rng.choice([64, 96, 128, 160, 192, 256]))
    units = [max(32, int(width / (2 ** i))) for i in range(depth)]
    return {
        "units": units,
        "dropout": float(rng.uniform(0.0, 0.4)),
        "batch_norm": bool(rng.integers(0, 2)),
        "l2": float(10 ** rng.uniform(np.log10(1e-6), np.log10(1e-4))),
        "lr": float(10 ** rng.uniform(np.log10(5e-5), np.log10(5e-3))),
        "batch_size": int(rng.choice([64, 128, 256])),
        "epochs": int(rng.integers(40, 121)),
    }


def build_model(input_dim, params, *, target):
    import tensorflow as tf

    reg = tf.keras.regularizers.l2(params["l2"]) if params["l2"] > 0 else None
    inputs = tf.keras.Input(shape=(input_dim,))
    x = inputs
    for units in params["units"]:
        x = tf.keras.layers.Dense(units, activation="relu", kernel_regularizer=reg)(x)
        if params["batch_norm"]:
            x = tf.keras.layers.BatchNormalization()(x)
        if params["dropout"] > 0:
            x = tf.keras.layers.Dropout(params["dropout"])(x)
    outputs = tf.keras.layers.Dense(target.classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def compile_model(model, params):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=params["lr"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def model_name(target, accuracy, params, *, pregame=False):
    tag = "OU" if target.totals else "ML"
    version = "_pregame_v1" if pregame else ""
    return (
        f"Trained-Model-{tag}-{accuracy * 100:.1f}"
        f"_d{len(params['units'])}"
        f"_u{params['units'][0]}"
        f"_dr{format_param(params['dropout'])}"
        f"_bn{int(params['batch_norm'])}"
        f"_l2{format_param(params['l2'])}"
        f"_lr{format_param(params['lr'])}"
        f"_bs{params['batch_size']}{version}.keras"
    )


def search(target, args, X_train, y_train, X_val, y_val, temp_path):
    import tensorflow as tf

    rng = np.random.default_rng(args.seed)
    best_loss, best_params = np.inf, None
    for trial in range(1, args.trials + 1):
        tf.keras.backend.clear_session()
        params = sample_params(rng)
        model = build_model(X_train.shape[1], params, target=target)
        compile_model(model, params)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
        ]
        history = model.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            epochs=params["epochs"], batch_size=params["batch_size"],
            callbacks=callbacks, verbose=0,
        )
        val_loss = float(np.min(history.history["val_loss"]))
        if not np.isfinite(val_loss):
            print(f"Trial {trial}/{args.trials}: val loss invalid, skipping")
            continue
        print(f"Trial {trial}/{args.trials}: val loss {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best_params = val_loss, params
            model.save(temp_path)
    return best_loss, best_params


def train(frame, target, args, model_dir):
    import tensorflow as tf

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    tf.config.optimizer.set_experimental_options({"remapping": False})
    X_train, X_val, X_test, y_train, y_val, y_test, medians = prepare_splits(
        frame, target, args.val_size, args.test_size,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_dir) as tmp:
        temp_path = Path(tmp) / ("best_uo_temp.keras" if target.totals else "best_ml_temp.keras")
        best_loss, params = search(target, args, X_train, y_train, X_val, y_val, temp_path)
        if params is None:
            print("No valid model trained.")
            return
        model = tf.keras.models.load_model(temp_path, compile=False)

    compile_model(model, params)
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Best val loss: {best_loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test loss: {loss:.4f}")

    name = model_name(target, accuracy, params, pregame="SnapshotDate" in frame)
    path = available_path(model_dir / name)
    model.save(path)
    save_schema(path, medians.index)
    np.savetxt(path.with_suffix(".medians.txt"), medians.to_numpy())
    print(f"Saved model: {path}")
    return path


def main(target, argv=None, *, db=DATASET_DB, model_dir=MODEL_DIR):
    parser = parser_for(
        f"Train NN {target.name} model (random search).",
        dataset=DEFAULT_DATASET, model_dir=model_dir, trials=50, neural=True,
    )
    args = parser.parse_args(argv)
    frame = command_data(parser, args, db)
    if not frame.empty:
        return train(frame, target, args, args.model_dir)
