"""Error metrics for RUL predictions, in cycles."""

from __future__ import annotations

import numpy as np


def _check(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("Predictions and targets must be equal-length 1-D arrays")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("Non-finite predictions or targets")
    return y_true, y_pred


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.mean(np.abs(y_pred - y_true)))


def bias(y_true, y_pred) -> float:
    """Mean signed error. Positive means the model predicts failure too late."""
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.mean(y_pred - y_true))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 scoring function (Saxena et al., 2008).

    Late predictions (d > 0) are penalised with exp(d/10) - 1 and early ones
    with exp(-d/13) - 1, because overestimating remaining life is the unsafe
    error. Summed over engines; lower is better.
    """
    y_true, y_pred = _check(y_true, y_pred)
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def all_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
    }
