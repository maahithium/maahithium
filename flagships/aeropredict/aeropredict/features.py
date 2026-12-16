"""Operating-condition normalisation, RUL targets, windows and tabular features.

Every statistic used here (condition centres, means, standard deviations) is
fitted on training engines only and then applied unchanged to validation and
test engines.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

# Sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21 (1-based). The other
# seven are constant or two-level quantised within an operating condition on all
# four subsets (within-condition std below 0.025), so they carry no wear signal.
SENSORS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
SENSOR_INDEX = np.array([3 + s - 1 for s in SENSORS])  # columns in the 24-wide arrays
DEFAULT_CAP = 125
DEFAULT_WINDOW = 30


class ConditionNormaliser:
    """Assign each cycle to an operating condition and z-score sensors per condition.

    FD002 and FD004 run at six altitude/Mach/throttle combinations that shift
    sensor levels far more than wear does. Clustering the three settings and
    normalising within each cluster removes that shift.
    """

    def __init__(self, n_conditions: int, seed: int = 0):
        if n_conditions < 1:
            raise ValueError("n_conditions must be >= 1")
        self.n_conditions = n_conditions
        self.seed = seed

    def fit(self, engines: dict[int, np.ndarray]) -> ConditionNormaliser:
        stacked = np.concatenate(list(engines.values()))
        settings, sensors = stacked[:, :3], stacked[:, SENSOR_INDEX]
        if self.n_conditions == 1:
            self.centres_ = settings.mean(axis=0, keepdims=True)
        else:
            km = KMeans(self.n_conditions, n_init=10, random_state=self.seed).fit(settings)
            self.centres_ = km.cluster_centers_
        labels = self.assign(settings)
        self.mean_ = np.zeros((self.n_conditions, len(SENSORS)))
        self.std_ = np.ones((self.n_conditions, len(SENSORS)))
        for c in range(self.n_conditions):
            members = sensors[labels == c]
            if len(members) < 2:
                raise ValueError(f"Operating condition {c} has fewer than two training cycles")
            self.mean_[c] = members.mean(axis=0)
            std = members.std(axis=0)
            self.std_[c] = np.where(std < 1e-8, 1.0, std)
        return self

    def assign(self, settings: np.ndarray) -> np.ndarray:
        distances = ((settings[:, None, :] - self.centres_[None, :, :]) ** 2).sum(axis=-1)
        return distances.argmin(axis=1)

    def transform(self, history: np.ndarray) -> np.ndarray:
        """Map one engine's (cycles, 24) array to (cycles, 14) normalised sensors."""
        labels = self.assign(history[:, :3])
        return (history[:, SENSOR_INDEX] - self.mean_[labels]) / self.std_[labels]


def rul_targets(n_cycles: int, cap: float = DEFAULT_CAP) -> np.ndarray:
    """Piecewise-linear target: remaining cycles, clipped at ``cap``.

    The last observed cycle of a run-to-failure engine has 0 cycles left.
    """
    return np.minimum(np.arange(n_cycles - 1, -1, -1, dtype=float), cap)


def windows(sequence: np.ndarray, window: int = DEFAULT_WINDOW) -> np.ndarray:
    """All windows ending at each cycle, shape (cycles, window, features).

    Window ``t`` contains cycles ``t - window + 1 .. t``, so it never sees the
    future. Cycles before the first observation are filled with the first row.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    padded = np.concatenate([np.repeat(sequence[:1], window - 1, axis=0), sequence])
    view = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    return np.ascontiguousarray(view.transpose(0, 2, 1))


def last_window(sequence: np.ndarray, window: int = DEFAULT_WINDOW) -> np.ndarray:
    return windows(sequence[-window:], window)[-1]


def summary_features(batch: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Tabular features from windows: last value, mean, std, least-squares slope.

    ``batch`` has shape (n, window, sensors); ``cycles`` holds the current cycle
    number (engine age), which is observed and therefore allowed as a feature.
    """
    n, length, _ = batch.shape
    t = np.arange(length, dtype=float)
    t -= t.mean()
    denom = max(float((t**2).sum()), 1.0)
    slope = np.einsum("t,nts->ns", t, batch) / denom
    return np.column_stack([batch[:, -1, :], batch.mean(axis=1), batch.std(axis=1), slope, np.asarray(cycles, float)])


def split_engines(ids, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Split engine ids (not rows) so no engine appears in both parts."""
    ids = np.array(sorted(ids))
    if len(ids) < 5 or len(set(ids.tolist())) != len(ids):
        raise ValueError("Need at least five unique engine ids")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    shuffled = np.random.default_rng(seed).permutation(ids)
    n_val = max(1, round(len(ids) * val_fraction))
    return sorted(shuffled[n_val:].tolist()), sorted(shuffled[:n_val].tolist())
