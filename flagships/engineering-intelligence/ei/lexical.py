"""BM25 search with SQLite FTS5.

FTS5 ships with Python's sqlite3 and implements Okapi BM25 (k1 = 1.2, b = 0.75).
The Porter stemmer is applied to both documents and queries.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Iterable

TOKEN = re.compile(r"[A-Za-z0-9]+")
MAX_QUERY_TERMS = 256


def query_terms(text: str) -> list[str]:
    """Unique alphanumeric tokens in order. Everything else, including FTS5
    operators and quotes, is dropped, so user input can never change the query
    syntax."""
    return list(dict.fromkeys(t.lower() for t in TOKEN.findall(text)))[:MAX_QUERY_TERMS]


class BM25Index:
    def __init__(self, docs: Iterable[tuple[str, str, str]], tokenizer: str = "porter unicode61 remove_diacritics 2"):
        """``docs`` yields (id, title, text). Built in memory."""
        self._lock = threading.Lock()
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(f"CREATE VIRTUAL TABLE docs USING fts5(doc_id UNINDEXED, title, body, tokenize='{tokenizer}')")
        seen = set()
        rows = []
        for doc_id, title, text in docs:
            if doc_id in seen:
                raise ValueError(f"Duplicate document id {doc_id!r}")
            seen.add(doc_id)
            rows.append((doc_id, title, text))
        if not rows:
            raise ValueError("Index needs at least one document")
        self._db.executemany("INSERT INTO docs VALUES (?, ?, ?)", rows)
        self._db.commit()
        self.size = len(rows)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        """Top ``k`` (doc id, score) pairs, best first. Scores are positive BM25."""
        terms = query_terms(query)
        if not terms:
            return []
        expression = " OR ".join(f'"{t}"' for t in terms)
        with self._lock:
            rows = self._db.execute(
                "SELECT doc_id, bm25(docs) AS s FROM docs WHERE docs MATCH ? ORDER BY s, doc_id LIMIT ?",
                (expression, k),
            ).fetchall()
        return [(doc_id, -score) for doc_id, score in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()
