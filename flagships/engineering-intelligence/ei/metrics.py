"""Retrieval metrics and paired significance tests.

nDCG uses graded relevance with gain = relevance and log2 discount, matching
trec_eval's ``ndcg_cut``. The test suite checks these against pytrec_eval.
"""

from __future__ import annotations

import math

import numpy as np

Run = dict[str, list[str]]  # query id -> ranked doc ids
Qrels = dict[str, dict[str, int]]


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int = 100) -> float:
    judged = {d for d, g in relevant.items() if g > 0}
    return len(judged & set(ranked[:k])) / len(judged) if judged else 0.0


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    return next((1.0 / (i + 1) for i, d in enumerate(ranked[:k]) if relevant.get(d, 0) > 0), 0.0)


def per_query(run: Run, qrels: Qrels) -> dict[str, dict[str, float]]:
    """Scores for every judged query. Queries missing from ``run`` score 0."""
    out = {}
    for qid, relevant in qrels.items():
        ranked = run.get(qid, [])
        out[qid] = {
            "ndcg@10": ndcg_at_k(ranked, relevant, 10),
            "recall@100": recall_at_k(ranked, relevant, 100),
            "mrr@10": mrr_at_k(ranked, relevant, 10),
        }
    return out


def mean_scores(scores: dict[str, dict[str, float]]) -> dict[str, float]:
    names = next(iter(scores.values())).keys()
    return {n: float(np.mean([s[n] for s in scores.values()])) for n in names}


def bootstrap_ci(values, n_resamples: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean over queries."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_resamples, len(values)))].mean(axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def paired_permutation_test(a, b, n_resamples: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a - b) = 0, by randomly flipping signs of the
    per-query differences (Smucker et al., 2007)."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    if diff.shape[0] == 0:
        raise ValueError("Need at least one paired observation")
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return float((1 + np.sum(null >= observed - 1e-12)) / (n_resamples + 1))
