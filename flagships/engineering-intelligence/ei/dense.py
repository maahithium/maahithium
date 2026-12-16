"""Dense retrieval: normalised embeddings and exact inner-product search."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

Encoder = Callable[[Sequence[str]], np.ndarray]


def doc_text(title: str, text: str) -> str:
    return f"{title}. {text}" if title else text


class DenseIndex:
    """Exact search over L2-normalised vectors. At BEIR scale (up to 58k
    documents here) a matrix product is fast enough, so no approximate index."""

    def __init__(self, ids: Sequence[str], vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(ids) != len(vectors):
            raise ValueError("Need one vector per id")
        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite embedding")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.ids = list(ids)
        self.vectors = vectors / np.where(norms == 0, 1, norms)

    @classmethod
    def build(cls, ids, texts, encoder: Encoder, cache: Path | None = None) -> DenseIndex:
        """Encode ``texts``, or load the vectors from ``cache`` if it exists."""
        if cache is not None and Path(cache).exists():
            return cls(ids, np.load(cache))
        vectors = np.asarray(encoder(list(texts)), dtype=np.float32)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)
        return cls(ids, vectors)

    def search(self, query_vectors: np.ndarray, k: int = 100) -> list[list[tuple[str, float]]]:
        """Top ``k`` (id, cosine) pairs for each query vector, best first."""
        q = np.atleast_2d(np.asarray(query_vectors, dtype=np.float32))
        q = q / np.where((n := np.linalg.norm(q, axis=1, keepdims=True)) == 0, 1, n)
        scores = q @ self.vectors.T
        k = min(k, scores.shape[1])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        results = []
        for row, candidates in zip(scores, top, strict=True):
            # Sort by score, then id, so ties are broken deterministically.
            ordered = sorted(candidates, key=lambda j: (-row[j], self.ids[j]))
            results.append([(self.ids[j], float(row[j])) for j in ordered])
        return results


def sentence_transformer(model: str, revision: str, batch_size: int = 64, query_prefix: str = "") -> Encoder:
    """Encoder backed by a pinned sentence-transformers checkpoint."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model, revision=revision, device="cpu", trust_remote_code=False)

    def encode(texts: Sequence[str]) -> np.ndarray:
        texts = [query_prefix + t for t in texts]
        return st.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)

    return encode
