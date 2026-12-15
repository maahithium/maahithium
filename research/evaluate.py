"""Synthetic rolling-origin baseline evaluation; not the original TimesFM study."""
from dataclasses import dataclass
from math import isfinite
from statistics import mean
from random import Random


@dataclass(frozen=True)
class Forecast:
    origin: int
    actual: float
    random_walk: float
    ar1: float


def _validate(values):
    if not values or any(not isinstance(v, (int, float)) or not isfinite(v) for v in values):
        raise ValueError("Expected a non-empty, finite numeric series")


def ar1_next(history):
    """Fit an intercept and AR(1) coefficient using only supplied history."""
    _validate(history)
    if len(history) < 3:
        raise ValueError("At least three observations required")
    x, y = history[:-1], history[1:]
    mx, my = mean(x), mean(y)
    denominator = sum((v - mx) ** 2 for v in x)
    if denominator == 0:
        return history[-1]
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / denominator
    return my + slope * (history[-1] - mx)


def rolling_evaluate(values, start=30, window=30, stop=None):
    """One-step evaluation: forecast at t using observations strictly before t."""
    values = list(values)
    _validate(values)
    stop = len(values) if stop is None else stop
    if not all(isinstance(n, int) for n in (start, window, stop)):
        raise ValueError("Indices and window must be integers")
    if not 3 <= window <= start < stop <= len(values):
        raise ValueError("Invalid chronological evaluation bounds")
    return [
        Forecast(t, values[t], values[t-1], ar1_next(values[t-window:t]))
        for t in range(start, stop)
    ]


def mae(rows, field):
    if field not in {"random_walk", "ar1"} or not rows:
        raise ValueError("Unknown forecast field or empty evaluation")
    return mean(abs(row.actual - getattr(row, field)) for row in rows)


def synthetic_series(count=160, seed=17):
    """Deterministic mean-reverting toy signal; no financial or external data."""
    rng = Random(seed)
    values = [100.0]
    for _ in range(count - 1):
        values.append(100 + .72 * (values[-1] - 100) + rng.gauss(0, 1.2))
    return values


if __name__ == "__main__":
    # Fixed split; no tuning or claim about out-of-sample real-world performance.
    rows = rolling_evaluate(synthetic_series(), start=100, window=40)
    print(f"Synthetic held-out forecasts: {len(rows)}")
    for model in ("random_walk", "ar1"):
        print(f"{model:12s} MAE = {mae(rows, model):.4f}")
