import hashlib
import json

import numpy as np
import pytest


def hashing_encoder(dim: int = 64):
    """Deterministic bag-of-words embedding, so tests need no model download."""

    def encode(texts):
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                token = token.strip(".,?")
                out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % dim] += 1
        return out

    return encode


def overlap_scorer(query, docs):
    """Stand-in cross-encoder: number of query words present in the document."""
    words = set(query.lower().split())
    return [len(words & set(d.lower().replace(".", " ").split())) for d in docs]


@pytest.fixture
def beir_dir(tmp_path):
    """A tiny dataset in BEIR layout. Query q3 is also document q3, as in ArguAna."""
    folder = tmp_path / "tiny"
    (folder / "qrels").mkdir(parents=True)
    corpus = [
        ("d1", "Pump vibration", "The pump vibration threshold is 4.5 mm/s."),
        ("d2", "Battery capacity", "Battery capacity fell to 4.2 amp hours."),
        ("d3", "Sensor noise", "Temperature sensor noise is 0.4 degrees."),
        ("d4", "Motor sampling", "The motor accelerometer samples at 800 Hz."),
        ("q3", "Pumps", "Pumps vibrate when bearings wear."),
    ]
    with open(folder / "corpus.jsonl", "w") as handle:
        for doc_id, title, text in corpus:
            handle.write(json.dumps({"_id": doc_id, "title": title, "text": text}) + "\n")
    queries = {
        "q1": "pump vibration threshold",
        "q2": "battery capacity amp hours",
        "q3": "why do pumps vibrate",
        "q9": "a query with no judgements",
    }
    with open(folder / "queries.jsonl", "w") as handle:
        for qid, text in queries.items():
            handle.write(json.dumps({"_id": qid, "text": text}) + "\n")
    (folder / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t2\nq2\td2\t1\nq3\td1\t1\nq3\td4\t0\n"
    )
    return folder
