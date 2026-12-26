"""Regularized logistic forecasts, with a market offset for moneyline models."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .features import SCHEMAS


def offset(frame, name):
    return frame.market.to_numpy() if name in ("calibration", "moneyline", "injury_moneyline") else np.zeros(len(frame))


def fit(frame, y, name, penalty):
    return _fit(frame, y, name, penalty, SCHEMAS[name])


def refit_variant(train, y, test, name, penalty, columns):
    """Score a research-only feature subset without changing the deployment schema."""
    return _predict(test, _fit(train, y, name, penalty, list(columns)))


def _fit(frame, y, name, penalty, columns):
    x = frame[columns].to_numpy()
    y = np.asarray(y, dtype=float)
    if not len(x) or set(y) != {0, 1}:
        raise ValueError("Training requires both classes")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    baseline = offset(frame, name)

    def objective(weights):
        logits = baseline + design @ weights
        loss = np.sum(np.logaddexp(0, logits) - y * logits)
        gradient = design.T @ (expit(logits) - y)
        return loss + penalty * weights @ weights / 2, gradient + penalty * weights

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return dict(name=name, columns=columns, mean=mean.tolist(), scale=scale.tolist(),
                weights=result.x.tolist(), penalty=penalty, games=len(frame))


def predict(frame, model):
    name, columns = model["name"], model["columns"]
    if name not in SCHEMAS or columns != SCHEMAS[name]:
        raise ValueError("Incompatible forecast schema")
    return _predict(frame, model)


def _predict(frame, model):
    name, columns = model["name"], model["columns"]
    x = frame[columns].to_numpy()
    mean, scale, weights = (np.asarray(model[k], dtype=float) for k in ("mean", "scale", "weights"))
    if (mean.shape != (len(columns),) or scale.shape != mean.shape or (scale <= 0).any()
            or weights.shape != (len(columns) + 1,)):
        raise ValueError("Invalid forecast parameters")
    logits = offset(frame, name) + weights[0] + ((x - mean) / scale) @ weights[1:]
    if not np.isfinite(logits).all():
        raise ValueError("Invalid forecast")
    return expit(logits)
