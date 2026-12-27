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
    y = np.asarray(y, dtype=float)
    if not len(frame) or set(y) != {0, 1}:
        raise ValueError("Training requires both classes")
    params = fit_ridge(frame[columns].to_numpy(), y, offset(frame, name), penalty)
    return dict(name=name, columns=columns, **params, penalty=penalty, games=len(frame))


def fit_ridge(x, y, baseline, penalty):
    """Fit a logistic correction to supplied logits, scaling from training rows only."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])

    def objective(weights):
        logits = baseline + design @ weights
        loss = np.sum(np.logaddexp(0, logits) - y * logits)
        gradient = design.T @ (expit(logits) - y)
        return loss + penalty * weights @ weights / 2, gradient + penalty * weights

    # A matched v2 validation fold needs more than 20 line-search steps near
    # its minimum. Keep the original convergence criteria and reject failures.
    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxls": 60})
    if not result.success:
        raise ValueError(result.message)
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=result.x.tolist())


def predict(frame, model):
    name, columns = model["name"], model["columns"]
    if name not in SCHEMAS or columns != SCHEMAS[name]:
        raise ValueError("Incompatible forecast schema")
    return _predict(frame, model)


def _predict(frame, model):
    return predict_ridge(frame[model["columns"]].to_numpy(), offset(frame, model["name"]), model)


def predict_ridge(x, baseline, model):
    mean, scale, weights = (np.asarray(model[k], dtype=float) for k in ("mean", "scale", "weights"))
    if (mean.shape != (x.shape[1],) or scale.shape != mean.shape or (scale <= 0).any()
            or weights.shape != (x.shape[1] + 1,)):
        raise ValueError("Invalid forecast parameters")
    logits = baseline + weights[0] + ((x - mean) / scale) @ weights[1:]
    if not np.isfinite(logits).all():
        raise ValueError("Invalid forecast")
    return expit(logits)
