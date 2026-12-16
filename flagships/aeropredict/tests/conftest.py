import numpy as np
import pytest


def synthetic_engine(rng, length, n_conditions=1):
    """One run-to-failure engine in the 24-column (settings + sensors) layout."""
    centres = np.array([[0, 0, 100], [10, 0.25, 100], [20, 0.7, 100], [25, 0.62, 60], [35, 0.84, 100], [42, 0.84, 100]])
    labels = rng.integers(0, n_conditions, length)
    settings = centres[labels] + rng.normal(0, 0.002, (length, 3))
    wear = (np.arange(length) / length) ** 2
    sensors = 100 + labels[:, None] * 5 + wear[:, None] * np.linspace(1, 3, 21) + rng.normal(0, 0.05, (length, 21))
    return np.column_stack([settings, sensors])


def write_subset(folder, name="FD001", n_train=12, n_test=6, seed=0, n_conditions=1):
    """Write train/test/RUL files in the original whitespace-separated format."""
    rng = np.random.default_rng(seed)

    def rows(engines):
        out = []
        for ident, block in engines.items():
            cycles = np.arange(1, len(block) + 1)
            out.append(np.column_stack([np.full(len(block), ident), cycles, block]))
        return np.concatenate(out)

    train = {i: synthetic_engine(rng, int(rng.integers(60, 120)), n_conditions) for i in range(1, n_train + 1)}
    test, rul = {}, []
    for i in range(1, n_test + 1):
        full = synthetic_engine(rng, int(rng.integers(60, 120)), n_conditions)
        end = int(len(full) * rng.uniform(0.3, 0.9))
        test[i] = full[:end]
        rul.append(len(full) - end)
    np.savetxt(folder / f"train_{name}.txt", rows(train), fmt="%.4f")
    np.savetxt(folder / f"test_{name}.txt", rows(test), fmt="%.4f")
    np.savetxt(folder / f"RUL_{name}.txt", np.array(rul), fmt="%d")
    return train, test, np.array(rul, float)


@pytest.fixture
def synthetic_dir(tmp_path):
    write_subset(tmp_path)
    return tmp_path
