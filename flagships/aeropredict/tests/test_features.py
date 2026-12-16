import numpy as np
import pytest

from aeropredict.features import (
    SENSORS,
    ConditionNormaliser,
    last_window,
    rul_targets,
    split_engines,
    summary_features,
    windows,
)

from .conftest import synthetic_engine


def test_rul_targets_are_capped_and_end_at_zero():
    np.testing.assert_array_equal(rul_targets(5, cap=3), [3, 3, 2, 1, 0])


def test_windows_pad_with_first_row_and_end_at_current_cycle():
    seq = np.arange(10, dtype=float).reshape(5, 2)
    w = windows(seq, 3)
    assert w.shape == (5, 3, 2)
    np.testing.assert_array_equal(w[0], [seq[0], seq[0], seq[0]])
    np.testing.assert_array_equal(w[4], seq[2:5])
    np.testing.assert_array_equal(last_window(seq, 3), seq[2:5])


def test_windows_never_see_future_cycles():
    seq = np.random.default_rng(0).normal(size=(40, 3))
    before = windows(seq, 10)[:20].copy()
    seq[20:] = 1e6
    np.testing.assert_array_equal(windows(seq, 10)[:20], before)


def test_summary_features_recover_linear_slope():
    ramp = (2.0 * np.arange(30))[None, :, None]  # slope 2 per cycle
    feats = summary_features(ramp, cycles=[30])
    last, mean, std, slope, cycle = feats[0]
    assert last == 58 and mean == 29 and slope == pytest.approx(2.0) and cycle == 30
    assert std == pytest.approx(np.std(ramp))


def test_condition_normaliser_removes_operating_condition_offsets():
    rng = np.random.default_rng(1)
    engines = {i: synthetic_engine(rng, 150, n_conditions=6) for i in range(10)}
    norm = ConditionNormaliser(6).fit(engines)
    stacked = np.concatenate(list(engines.values()))
    z = norm.transform(stacked)
    labels = norm.assign(stacked[:, :3])
    assert z.shape == (len(stacked), len(SENSORS))
    assert len(np.unique(labels)) == 6
    for c in range(6):
        np.testing.assert_allclose(z[labels == c].mean(axis=0), 0, atol=1e-8)


def test_condition_normaliser_statistics_ignore_held_out_engines():
    rng = np.random.default_rng(2)
    fit_on = {i: synthetic_engine(rng, 100) for i in range(5)}
    held_out = synthetic_engine(rng, 100)
    norm = ConditionNormaliser(1).fit(fit_on)
    mean_before = norm.mean_.copy()
    norm.transform(held_out * 50)  # transforming other data must not refit
    np.testing.assert_array_equal(norm.mean_, mean_before)


def test_split_engines_is_disjoint_complete_and_seeded():
    train, val = split_engines(range(1, 101), 0.2, seed=3)
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(range(1, 101))
    assert len(val) == 20
    assert split_engines(range(1, 101), 0.2, seed=3) == (train, val)
    assert split_engines(range(1, 101), 0.2, seed=4)[1] != val


def test_split_engines_rejects_too_few_engines():
    with pytest.raises(ValueError):
        split_engines([1, 2, 3], 0.2, seed=0)
