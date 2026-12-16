"""Baselines and sequence models behind one fit/predict interface.

Every model receives the same inputs: windows of shape (n, window, sensors),
the current cycle number of each window, and capped RUL targets. Validation
data is used only for early stopping of the neural models.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .features import summary_features


@dataclass
class FitInfo:
    epochs_run: int = 0
    best_epoch: int = 0
    history: list[float] = field(default_factory=list)  # validation RMSE per epoch


class ConstantModel:
    """Predicts the mean training target. Any useful model must beat this."""

    name = "constant"

    def __init__(self, seed: int = 0, cap: float = 125):
        self.cap = cap

    def fit(self, x, cycles, y, x_val, cycles_val, y_val) -> FitInfo:
        self.value_ = float(np.mean(y))
        return FitInfo()

    def predict(self, x, cycles) -> np.ndarray:
        return np.full(len(x), self.value_)


class RidgeModel:
    """L2-regularised linear regression on window summary features."""

    name = "ridge"

    def __init__(self, seed: int = 0, cap: float = 125, alpha: float = 1.0):
        self.cap = cap
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, x, cycles, y, x_val, cycles_val, y_val) -> FitInfo:
        self.model.fit(summary_features(x, cycles), y)
        return FitInfo()

    def predict(self, x, cycles) -> np.ndarray:
        return np.clip(self.model.predict(summary_features(x, cycles)), 0, self.cap)


class GradientBoostingModel:
    """Histogram gradient-boosted trees on window summary features.

    Fixed hyperparameters, chosen before looking at test results.
    """

    name = "gbt"

    def __init__(self, seed: int = 0, cap: float = 125):
        self.cap = cap
        self.model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=400,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, x, cycles, y, x_val, cycles_val, y_val) -> FitInfo:
        self.model.fit(summary_features(x, cycles), y)
        return FitInfo()

    def predict(self, x, cycles) -> np.ndarray:
        return np.clip(self.model.predict(summary_features(x, cycles)), 0, self.cap)


class _CNN(nn.Module):
    def __init__(self, n_sensors: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_sensors, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, window, sensors)
        h = self.conv(x.transpose(1, 2))
        pooled = torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1)
        return self.head(pooled).squeeze(-1)


class _LSTM(nn.Module):
    def __init__(self, n_sensors: int):
        super().__init__()
        self.lstm = nn.LSTM(n_sensors, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class TorchSequenceModel:
    """Trains a sequence network with Adam and early stopping on validation RMSE.

    Targets are divided by the cap so the network regresses values in [0, 1].
    The learning rate halves after three epochs without validation improvement.
    The weights from the best validation epoch are restored at the end.
    """

    architectures = {"cnn": _CNN, "lstm": _LSTM}

    def __init__(
        self,
        architecture: str,
        seed: int = 0,
        cap: float = 125,
        max_epochs: int = 60,
        patience: int = 10,
        batch_size: int = 256,
        lr: float = 1e-3,
    ):
        if architecture not in self.architectures:
            raise ValueError(f"Unknown architecture {architecture!r}")
        self.name = architecture
        self.seed, self.cap = seed, cap
        self.max_epochs, self.patience = max_epochs, patience
        self.batch_size, self.lr = batch_size, lr

    def _predict_scaled(self, x: np.ndarray) -> np.ndarray:
        self.net_.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(x), 4096):
                batch = torch.from_numpy(x[start : start + 4096].astype(np.float32))
                outputs.append(self.net_(batch).numpy())
        return np.concatenate(outputs) if outputs else np.empty(0)

    def fit(self, x, cycles, y, x_val, cycles_val, y_val) -> FitInfo:
        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        self.net_ = self.architectures[self.name](x.shape[2])
        optimiser = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=3)
        xt = torch.from_numpy(x.astype(np.float32))
        yt = torch.from_numpy((np.asarray(y) / self.cap).astype(np.float32))
        info, best, best_state, stale = FitInfo(), np.inf, None, 0
        for epoch in range(1, self.max_epochs + 1):
            self.net_.train()
            order = torch.randperm(len(xt), generator=generator)
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                optimiser.zero_grad()
                loss = nn.functional.mse_loss(self.net_(xt[idx]), yt[idx])
                loss.backward()
                optimiser.step()
            val_pred = np.clip(self._predict_scaled(x_val), 0, 1) * self.cap
            score = float(np.sqrt(np.mean((val_pred - y_val) ** 2)))
            scheduler.step(score)
            info.history.append(score)
            info.epochs_run = epoch
            if score < best - 1e-4:
                best, best_state, stale, info.best_epoch = score, copy.deepcopy(self.net_.state_dict()), 0, epoch
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        return info

    def predict(self, x, cycles) -> np.ndarray:
        return np.clip(self._predict_scaled(x), 0, 1) * self.cap


MODEL_NAMES = ("constant", "ridge", "gbt", "cnn", "lstm")


def build(name: str, seed: int, cap: float, max_epochs: int = 60):
    if name == "constant":
        return ConstantModel(seed, cap)
    if name == "ridge":
        return RidgeModel(seed, cap)
    if name == "gbt":
        return GradientBoostingModel(seed, cap)
    if name in TorchSequenceModel.architectures:
        return TorchSequenceModel(name, seed=seed, cap=cap, max_epochs=max_epochs)
    raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
