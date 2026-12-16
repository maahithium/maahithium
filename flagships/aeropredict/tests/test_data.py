import zipfile

import numpy as np
import pytest

from aeropredict import data


def _rows(*cycles_per_engine):
    out = []
    for ident, cycles in enumerate(cycles_per_engine, start=1):
        for c in cycles:
            out.append(" ".join(str(v) for v in [ident, c, *np.ones(24)]))
    return "\n".join(out)


def test_parse_rows_groups_by_engine():
    engines = data.parse_rows(_rows([1, 2, 3], [1, 2]))
    assert sorted(engines) == [1, 2]
    assert engines[1].shape == (3, 24)
    assert engines[2].shape == (2, 24)


@pytest.mark.parametrize(
    "text",
    [
        "1 1 0 0",  # too few columns
        _rows([1, 3]),  # missing cycle 2
        _rows([2, 1]),  # out of order
        _rows([1, 2]).replace("1.0", "nan", 1),  # non-finite value
    ],
)
def test_parse_rows_rejects_malformed_input(text):
    with pytest.raises(ValueError):
        data.parse_rows(text)


def test_load_subset_matches_rul_to_test_engines(synthetic_dir):
    subset = data.load_subset(synthetic_dir, "FD001")
    assert len(subset.test) == len(subset.test_rul) == 6
    assert len(subset.train) == 12


def test_load_subset_rejects_rul_length_mismatch(synthetic_dir):
    (synthetic_dir / "RUL_FD001.txt").write_text("10\n20\n")
    with pytest.raises(ValueError, match="RUL file"):
        data.load_subset(synthetic_dir, "FD001")


def test_load_subset_rejects_unknown_name(synthetic_dir):
    with pytest.raises(ValueError, match="Unknown subset"):
        data.load_subset(synthetic_dir, "FD009")


def test_download_rejects_archive_with_wrong_checksum(tmp_path):
    fake = tmp_path / "fake.zip"
    with zipfile.ZipFile(fake, "w") as bundle:
        bundle.writestr("train_FD001.txt", "1 1")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.download(tmp_path / "out", url=fake.as_uri(), attempts=1)
    assert not (tmp_path / "out" / "train_FD001.txt").exists()
