import numpy as np
import pytest

from ei.dense import DenseIndex
from ei.fusion import ScoreCache, reciprocal_rank_fusion, rerank
from ei.lexical import BM25Index, query_terms

DOCS = [
    ("a", "Pump vibration", "Pumps vibrate when bearings wear out."),
    ("b", "Battery", "Battery capacity and state of charge."),
    ("c", "Sensor", "Temperature sensor measurement uncertainty."),
]


@pytest.fixture
def bm25():
    index = BM25Index(DOCS)
    yield index
    index.close()


def test_bm25_ranks_matching_document_first(bm25):
    assert bm25.search("temperature uncertainty")[0][0] == "c"


def test_bm25_stems_queries_and_documents(bm25):
    assert bm25.search("pump vibrating")[0][0] == "a"


def test_bm25_scores_are_positive_and_sorted(bm25):
    scores = [s for _, s in bm25.search("battery sensor pump")]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)


def test_fts_operators_in_user_input_are_treated_as_text(bm25):
    for hostile in ['" OR * ( NEAR -', "battery AND NOT", "title:battery", "'; DROP TABLE docs; --"]:
        bm25.search(hostile)  # must not raise a syntax error
    assert bm25.search("battery AND NOT")[0][0] == "b"
    assert query_terms('"x" OR (y)') == ["x", "or", "y"]


def test_bm25_returns_nothing_for_unknown_terms(bm25):
    assert bm25.search("zebra") == [] and bm25.search("!!!") == []


def test_bm25_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        BM25Index([DOCS[0], DOCS[0]])


def test_dense_search_orders_by_cosine_and_breaks_ties_by_id():
    index = DenseIndex(["x", "b", "a"], np.array([[1, 0], [0, 1], [0, 1]], dtype=float))
    assert [d for d, _ in index.search(np.array([0, 2.0]), k=3)[0]] == ["a", "b", "x"]
    assert index.search(np.array([1.0, 0]), k=1)[0] == [("x", pytest.approx(1.0))]


def test_dense_build_reuses_cached_vectors(tmp_path):
    calls = []

    def encoder(texts):
        calls.append(len(texts))
        return np.eye(len(texts))

    cache = tmp_path / "v.npy"
    first = DenseIndex.build(["a", "b"], ["x", "y"], encoder, cache=cache)
    second = DenseIndex.build(["a", "b"], ["x", "y"], encoder, cache=cache)
    assert calls == [2]
    np.testing.assert_array_equal(first.vectors, second.vectors)


def test_dense_rejects_non_finite_vectors():
    with pytest.raises(ValueError):
        DenseIndex(["a"], np.array([[np.nan, 1.0]]))


def test_reciprocal_rank_fusion_matches_formula():
    fused = dict(reciprocal_rank_fusion([[("a", 9), ("b", 8)], [("b", 0.9), ("c", 0.1)]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert list(fused) == ["b", "a", "c"]


def test_rerank_reorders_head_and_keeps_tail():
    ranked = rerank([("a", 3), ("b", 2), ("c", 1)], {"a": 0.1, "b": 0.9}, depth=2)
    assert [d for d, _ in ranked] == ["b", "a", "c"]


def test_score_cache_scores_each_pair_once_and_resumes(tmp_path):
    calls = []

    def scorer(query, docs):
        calls.append(list(docs))
        return [len(d) for d in docs]

    texts = {"a": "x", "b": "yy", "c": "zzz"}
    path = tmp_path / "scores.jsonl"
    cache = ScoreCache(scorer, path)
    assert cache.get("q", "query", ["a", "b"], texts) == ({"a": 1, "b": 2}, True)
    assert cache.get("q", "query", ["b", "a"], texts) == ({"b": 2, "a": 1}, False)
    cache.close()
    resumed = ScoreCache(scorer, path)
    assert resumed.get("q", "query", ["a", "c"], texts) == ({"a": 1, "c": 3}, True)
    resumed.close()
    assert calls == [["x", "yy"], ["zzz"]]
