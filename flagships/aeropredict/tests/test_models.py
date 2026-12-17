import numpy as np
import pytest

from aeropredict.metrics import rmse
from aeropredict.models import MODEL_NAMES, TorchSequenceModel, build


def _problem(seed, n=1500, window=10, sensors=4, cap=125):
    """Target depends on the last value of sensor 0 and the trend of sensor 1."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, window, sensors)).astype(np.float32)
    y = np.clip(60 + 25 * x[:, -1, 0] + 15 * (x[:, -1, 1] - x[:, 0, 1]), 0, cap)
    cycles = rng.integers(1, 300, n).astype(float)
    return x, cycles, y


@pytest.mark.parametrize("name", [m for m in MODEL_NAMES if m != "constant"])
def test_models_beat_constant_baseline_on_held_out_data(name):
    x, c, y = _problem(0)
    xv, cv, yv = _problem(1, n=400)
    baseline = build("constant", 0, 125)
    baseline.fit(x, c, y, xv, cv, yv)
    model = build(name, 0, 125, max_epochs=15)
    model.fit(x, c, y, xv, cv, yv)
    pred = model.predict(xv, cv)
    assert pred.shape == yv.shape
    assert pred.min() >= 0 and pred.max() <= 125
    assert rmse(yv, pred) < 0.7 * rmse(yv, baseline.predict(xv, cv))


@pytest.mark.parametrize("architecture", ["cnn", "lstm"])
def test_torch_training_is_deterministic_for_a_seed(architecture):
    x, c, y = _problem(0, n=300)
    preds = []
    for _ in range(2):
        model = TorchSequenceModel(architecture, seed=7, max_epochs=3)
        model.fit(x, c, y, x[:50], c[:50], y[:50])
        preds.append(model.predict(x[:20], c[:20]))
    np.testing.assert_array_equal(preds[0], preds[1])


def test_early_stopping_restores_best_validation_epoch():
    x, c, y = _problem(0, n=300)
    model = TorchSequenceModel("cnn", seed=0, max_epochs=6, patience=2)
    info = model.fit(x, c, y, x[:80], c[:80], y[:80])
    assert 1 <= info.best_epoch <= info.epochs_run == len(info.history)
    restored = rmse(y[:80], model.predict(x[:80], c[:80]))
    assert restored == pytest.approx(min(info.history), abs=1e-3)


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        build("transformer", 0, 125)
