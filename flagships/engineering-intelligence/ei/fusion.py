"""Combine and re-rank result lists."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

Ranking = list[tuple[str, float]]


def reciprocal_rank_fusion(rankings: Sequence[Ranking], k: int = 60, depth: int = 100) -> Ranking:
    """RRF (Cormack et al., 2009): score(d) = sum over lists of 1 / (k + rank).

    Uses ranks only, so BM25 scores and cosine similarities need no calibration.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:depth]


def rerank(candidates: Ranking, scores: dict[str, float], depth: int = 100) -> Ranking:
    """Order the first ``depth`` candidates by ``scores[doc_id]``.

    Candidates below ``depth`` keep their order after the re-ranked block.
    """
    head, tail = candidates[:depth], candidates[depth:]
    rescored = sorted(((doc_id, float(scores[doc_id])) for doc_id, _ in head), key=lambda item: (-item[1], item[0]))
    return rescored + tail


class ScoreCache:
    """Cross-encoder scores keyed by (query id, doc id), appended to a JSONL file.

    Re-ranking is the slowest stage, so a run that is interrupted can resume,
    and two candidate lists for the same query share scores.
    """

    def __init__(self, scorer: Callable, path: Path | None = None):
        self.scorer, self.path, self.scores = scorer, path, {}
        if path is not None and Path(path).exists():
            with open(path) as handle:
                for line in handle:
                    qid, did, score = json.loads(line)
                    self.scores[(qid, did)] = score
        self._out = open(path, "a") if path is not None else None  # noqa: SIM115

    def get(self, qid: str, query: str, doc_ids: Sequence[str], texts: dict[str, str]) -> tuple[dict[str, float], bool]:
        """Scores for ``doc_ids``; the flag is True if any had to be computed."""
        missing = [d for d in dict.fromkeys(doc_ids) if (qid, d) not in self.scores]
        if missing:
            for doc_id, score in zip(missing, self.scorer(query, [texts[d] for d in missing]), strict=True):
                self.scores[(qid, doc_id)] = float(score)
                if self._out:
                    self._out.write(json.dumps([qid, doc_id, float(score)]) + "\n")
            if self._out:
                self._out.flush()
        return {d: self.scores[(qid, d)] for d in doc_ids}, bool(missing)

    def close(self) -> None:
        if self._out:
            self._out.close()


def cross_encoder(model: str, revision: str, batch_size: int = 64, max_length: int = 512) -> Callable:
    """Scorer backed by a pinned sentence-transformers cross-encoder."""
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder(model, revision=revision, device="cpu", max_length=max_length)

    def score(query: str, docs: Sequence[str]):
        return ce.predict([(query, d) for d in docs], batch_size=batch_size, show_progress_bar=False)

    return score
