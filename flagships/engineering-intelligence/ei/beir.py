"""Download and load BEIR datasets (Thakur et al., 2021) with checksums."""

from __future__ import annotations

import csv
import hashlib
import json
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
# SHA-256 of the archives downloaded on 2026-12-16.
CHECKSUMS = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    "fiqa": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    "arguana": "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b",
}


@dataclass(frozen=True)
class Dataset:
    name: str
    corpus: dict[str, dict[str, str]]  # doc id -> {"title", "text"}
    queries: dict[str, str]  # query id -> text, only queries with judgements
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: graded relevance}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, data_dir: Path, attempts: int = 4) -> Path:
    """Fetch ``<name>.zip`` if needed, verify it and extract it under ``data_dir``."""
    if name not in CHECKSUMS:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {sorted(CHECKSUMS)}")
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{name}.zip"
    if not archive.exists() or _sha256(archive) != CHECKSUMS[name]:
        for attempt in range(1, attempts + 1):
            try:
                with urllib.request.urlopen(f"{BASE_URL}/{name}.zip", timeout=300) as response:
                    archive.with_suffix(".part").write_bytes(response.read())
                break
            except OSError:
                if attempt == attempts:
                    raise
                time.sleep(5 * attempt)
        archive.with_suffix(".part").replace(archive)
    if _sha256(archive) != CHECKSUMS[name]:
        raise ValueError(f"Checksum mismatch for {archive}")
    if not (data_dir / name / "corpus.jsonl").exists():
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(data_dir)
    return data_dir / name


def load(folder: Path, split: str = "test") -> Dataset:
    """Load a dataset in BEIR layout: corpus.jsonl, queries.jsonl, qrels/<split>.tsv."""
    folder = Path(folder)
    corpus = {}
    with open(folder / "corpus.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            corpus[str(row["_id"])] = {"title": row.get("title") or "", "text": row.get("text") or ""}
    qrels: dict[str, dict[str, int]] = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)  # header: query-id, corpus-id, score
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)
    queries = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if str(row["_id"]) in qrels:
                queries[str(row["_id"])] = row["text"]
    missing = set(qrels) - set(queries)
    if missing:
        raise ValueError(f"{len(missing)} judged queries have no text, e.g. {sorted(missing)[:3]}")
    return Dataset(folder.name, corpus, queries, qrels)
