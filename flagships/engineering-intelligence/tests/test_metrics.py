import numpy as np
import pytest

from ei.metrics import (
    bootstrap_ci,
    mrr_at_k,
    ndcg_at_k,
    paired_permutation_test,
    per_query,
    recall_at_k,
)


def test_hand_computed_values():
    relevant = {"a": 2, "b": 1}
    # DCG = 1/log2(2) + 2/log2(3); ideal = 2/log2(2) + 1/log2(3)
    expected = (1 + 2 / np.log2(3)) / (2 + 1 / np.log2(3))
    assert ndcg_at_k(["b", "a", "x"], relevant) == pytest.approx(expected)
    assert recall_at_k(["x", "a"], relevant, k=2) == 0.5
    assert mrr_at_k(["x", "y", "b"], relevant) == pytest.approx(1 / 3)
    assert ndcg_at_k([], relevant) == 0.0


def test_metrics_match_pytrec_eval_on_random_runs():
    pytrec_eval = pytest.importorskip("pytrec_eval")
    rng = np.random.default_rng(0)
    docs = [f"d{i}" for i in range(60)]
    qrels, run_scores = {}, {}
    for q in range(40):
        judged = rng.choice(docs, size=int(rng.integers(1, 8)), replace=False)
        qrels[f"q{q}"] = {d: int(rng.integers(1, 3)) for d in judged}
        retrieved = rng.choice(docs, size=50, replace=False)
        run_scores[f"q{q}"] = {d: float(50 - i) for i, d in enumerate(retrieved)}
    ours = per_query({q: list(r) for q, r in run_scores.items()}, qrels)
    theirs = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100", "recip_rank"}).evaluate(run_scores)
    for q in qrels:
        assert ours[q]["ndcg@10"] == pytest.approx(theirs[q]["ndcg_cut_10"], abs=1e-9)
        assert ours[q]["recall@100"] == pytest.approx(theirs[q]["recall_100"], abs=1e-9)
        # trec_eval's recip_rank has no cut-off; only compare when the hit is in the top 10.
        if ours[q]["mrr@10"] > 0:
            assert ours[q]["mrr@10"] == pytest.approx(theirs[q]["recip_rank"], abs=1e-9)


def test_permutation_test_detects_consistent_differences_only():
    rng = np.random.default_rng(1)
    a = rng.uniform(0.3, 0.7, 200)
    assert paired_permutation_test(a, a) == 1.0
    assert paired_permutation_test(a + 0.05, a) < 0.001
    noise = rng.normal(0, 0.1, 200)
    assert paired_permutation_test(a + noise - noise.mean(), a) > 0.5


def test_bootstrap_interval_contains_the_mean():
    values = np.random.default_rng(2).uniform(size=300)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high and high - low < 0.1
