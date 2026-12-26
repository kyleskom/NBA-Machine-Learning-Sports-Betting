"""Small CPU-only Keras experiments with a fixed, externally supplied logit offset.

Pass no-vig market logits for moneylines and zeros for binary non-push totals.
The model consumes raw feature arrays in training order and a separate offset.
Each run uses a fixed number of full-batch updates and no held-out labels.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import expit


def _params(widths, l2, dropout, rate, epochs):
    return dict(widths=widths, l2=l2, dropout=dropout, rate=rate, epochs=epochs, seed=417)


CONFIGS = {
    "n8": _params([8], .08, 0., .005, 8),
    "n8s": _params([8], .02, 0., .002, 12),
    "n16": _params([16], .02, .15, .003, 16),
    "n16d": _params([16], .005, .30, .002, 24),
    "n24x8": _params([24, 8], .01, .15, .002, 16),
    "n32x12": _params([32, 12], .002, .25, .003, 24),
}


@lru_cache(maxsize=1)
def _runtime():
    # Keep the forecast-only CLI usable without the optional TensorFlow runtime.
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        # A caller may already have initialized the process-wide thread pools.
        pass
    return tf


def _inputs(features, offset):
    x = np.asarray(features, dtype=np.float32)
    base = np.asarray(offset, dtype=np.float32)
    if base.ndim == 0 and x.ndim == 2:
        base = np.full(len(x), base, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 1 or base.shape not in ((len(x),), (len(x), 1)):
        raise ValueError("Expected a nonempty feature matrix and one logit per row")
    if not np.isfinite(x).all() or not np.isfinite(base).all():
        raise ValueError("Non-finite neural input")
    return x, base.reshape(-1, 1)


def _network(tf, train, params):
    keras = tf.keras
    features = keras.Input((train.shape[1],), name="features")
    offset = keras.Input((1,), name="offset")
    mean = train.mean(axis=0, dtype=np.float64)
    variance = train.var(axis=0, dtype=np.float64)
    variance[variance < 1e-12] = 1.
    hidden = keras.layers.Normalization(mean=mean.tolist(), variance=variance.tolist(),
                                        name="training_scale")(features)
    regularize = keras.regularizers.L2(params["l2"])
    for i, width in enumerate(params["widths"]):
        seed = params["seed"] + 2 * i
        hidden = keras.layers.Dense(
            width, activation="tanh", kernel_regularizer=regularize,
            kernel_initializer=keras.initializers.GlorotUniform(seed=seed),
        )(hidden)
        if params["dropout"]:
            hidden = keras.layers.Dropout(params["dropout"], seed=seed + 1)(hidden)
    # Before training, the prediction is exactly the supplied baseline.
    residual = keras.layers.Dense(1, kernel_initializer="zeros", kernel_regularizer=regularize,
                                  name="correction")(hidden)
    logits = keras.layers.Add(name="logits")([offset, residual])
    return keras.Model([features, offset], logits)


def _score(model, inputs):
    predictions = model(inputs, training=False).numpy().reshape(-1).astype(float)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite neural predictions")
    return predictions


def predict_variant(train, y, test, offset_train, offset_test, params, save=None, *, regression=False):
    """Fit a binary probability or a continuous correction on training rows only.

    If save is a directory, write a Keras inference model including normalization
    and verify reloaded predictions on the supplied test features.
    """
    x, base = _inputs(train, offset_train)
    held = _inputs(test, offset_test)
    labels = np.asarray(y, dtype=np.float32)
    if labels.shape not in ((len(x),), (len(x), 1)) or not np.isfinite(labels).all():
        raise ValueError("Expected one finite label per training row")
    if not regression and set(np.unique(labels)) != {0., 1.}:
        raise ValueError("Expected one binary label per row and both classes in training")
    if x.shape[1] != held[0].shape[1]:
        raise ValueError("Training and test feature counts differ")

    tf = _runtime()
    with tf.device("/CPU:0"):
        tf.keras.backend.clear_session()
        tf.random.set_seed(params["seed"])
        model = _network(tf, x, params)
        # Eager updates avoid repeating tf.data setup and graph compilation
        # for each small walk-forward fit. One update consumes the whole fold.
        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=params["rate"])
        inputs = (tf.constant(x), tf.constant(base))
        target = tf.constant(labels.reshape(-1, 1))
        for _ in range(params["epochs"]):
            with tf.GradientTape() as tape:
                logits = model(inputs, training=True)
                errors = (tf.square(target - logits) if regression else
                          tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=logits))
                loss = tf.reduce_mean(errors)
                loss += tf.add_n(model.losses)
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables, strict=True))

        inference = model if regression else tf.keras.Model(
            model.inputs, tf.keras.layers.Activation("sigmoid")(model.output))
        predictions = _score(inference, held)
        if save is not None:
            directory = Path(save)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "model.keras"
            inference.save(path)
            reloaded = tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(_score(reloaded, held), predictions, rtol=1e-6, atol=1e-7)
            # Pure numeric inference keeps native TensorFlow startup messages
            # out of CLI JSON and avoids initializing a training runtime per slate.
            scale = inference.get_layer("training_scale")
            np.savez(directory / "model.npz", *inference.get_weights(),
                     mean=scale.mean.numpy(), std=np.sqrt(scale.variance.numpy()))
            replay = predict_saved(*held, directory, regression=regression)
            np.testing.assert_allclose(replay, predictions, rtol=1e-6, atol=1e-7)
            (directory / "params.json").write_text(json.dumps(params, indent=2, allow_nan=False) + "\n")
        return predictions


def predict_saved(features, offset, save, *, regression=False):
    """Evaluate the exported tanh layers and the linear logit correction."""
    x, base = _inputs(features, offset)
    with np.load(Path(save) / "model.npz", allow_pickle=False) as weights:
        hidden = (x - weights["mean"]) / weights["std"]
        last = len(weights.files) - 4  # mean, std and the final kernel/bias
        for i in range(0, last + 1, 2):
            hidden = hidden @ weights[f"arr_{i}"] + weights[f"arr_{i+1}"]
            if i < last:
                hidden = np.tanh(hidden)
    scores = base + hidden
    return (scores if regression else expit(scores)).ravel().astype(float)
