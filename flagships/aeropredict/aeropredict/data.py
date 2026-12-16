"""Download, verify and parse the NASA C-MAPSS turbofan degradation files."""

from __future__ import annotations

import hashlib
import io
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCHIVE_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
# Number of distinct operating conditions per subset, from the NASA readme.
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
N_COLUMNS = 26  # unit, cycle, 3 operational settings, 21 sensors
SETTING_COLUMNS = slice(2, 5)
SENSOR_COLUMNS = slice(5, 26)


@dataclass(frozen=True)
class Subset:
    """One C-MAPSS subset.

    ``train`` and ``test`` map engine id to an array of shape (cycles, 24):
    three operational settings followed by 21 sensor readings.
    ``test_rul[i]`` is the true remaining life after the last observed cycle
    of test engine ``i + 1``.
    """

    name: str
    train: dict[int, np.ndarray]
    test: dict[int, np.ndarray]
    test_rul: np.ndarray


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(data_dir: Path, url: str = ARCHIVE_URL, attempts: int = 5) -> Path:
    """Fetch the archive once, check its SHA-256 and extract the text files.

    The NASA host redirects to S3, which occasionally times out, so the
    download is retried with a short backoff.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "CMAPSSData.zip"
    if not archive.exists() or sha256(archive) != ARCHIVE_SHA256:
        payload = None
        for attempt in range(1, attempts + 1):
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    payload = response.read()
                break
            except OSError:
                if attempt == attempts:
                    raise
                time.sleep(5 * attempt)
        tmp = archive.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(archive)
    actual = sha256(archive)
    if actual != ARCHIVE_SHA256:
        raise ValueError(f"Checksum mismatch for {archive}: {actual}")
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if name.endswith(".txt"):
                (data_dir / Path(name).name).write_bytes(bundle.read(name))
    return data_dir


def parse_rows(text: str | io.TextIOBase | Path) -> dict[int, np.ndarray]:
    """Parse whitespace-separated C-MAPSS rows into per-engine arrays.

    Rejects files with the wrong column count, non-finite values, or cycles
    that are not 1, 2, 3, ... for every engine.
    """
    if isinstance(text, str):
        text = io.StringIO(text)
    rows = np.loadtxt(text, ndmin=2)
    if rows.shape[1] != N_COLUMNS or len(rows) == 0:
        raise ValueError(f"Expected {N_COLUMNS} columns, got shape {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite values in C-MAPSS rows")
    ids = rows[:, 0]
    if np.any(ids < 1) or np.any(ids != np.floor(ids)):
        raise ValueError("Engine identifiers must be positive integers")
    engines: dict[int, np.ndarray] = {}
    for ident in np.unique(ids).astype(int):
        block = rows[ids == ident]
        if not np.array_equal(block[:, 1], np.arange(1, len(block) + 1)):
            raise ValueError(f"Engine {ident}: cycles are not contiguous from 1")
        engines[int(ident)] = block[:, 2:].copy()
    return engines


def load_subset(data_dir: Path, name: str) -> Subset:
    if name not in SUBSETS:
        raise ValueError(f"Unknown subset {name!r}; expected one of {SUBSETS}")
    data_dir = Path(data_dir)
    train = parse_rows(data_dir / f"train_{name}.txt")
    test = parse_rows(data_dir / f"test_{name}.txt")
    rul = np.loadtxt(data_dir / f"RUL_{name}.txt", ndmin=1)
    if sorted(test) != list(range(1, len(test) + 1)):
        raise ValueError(f"{name}: test engine ids are not 1..{len(test)}")
    if rul.shape != (len(test),) or np.any(rul < 0) or not np.isfinite(rul).all():
        raise ValueError(f"{name}: RUL file does not match the test engines")
    return Subset(name=name, train=train, test=test, test_rul=rul.astype(float))
