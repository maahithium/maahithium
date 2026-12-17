import zipfile

import pytest

from ei import beir
from ei.benchmark import METHODS, run_dataset

from .conftest import hashing_encoder, overlap_scorer


def test_load_keeps_only_judged_queries_and_positive_grades(beir_dir):
    data = beir.load(beir_dir)
    assert sorted(data.queries) == ["q1", "q2", "q3"]
    assert data.qrels["q3"] == {"d1": 1}  # grade-0 judgement dropped
    assert data.qrels["q1"] == {"d1": 2}
    assert len(data.corpus) == 5


def test_load_rejects_judged_query_without_text(beir_dir):
    with open(beir_dir / "qrels" / "test.tsv", "a") as handle:
        handle.write("q404\td1\t1\n")
    with pytest.raises(ValueError, match="no text"):
        beir.load(beir_dir)


def test_download_rejects_unknown_dataset_and_bad_checksum(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Unknown dataset"):
        beir.download("msmarco", tmp_path)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    with zipfile.ZipFile(mirror / "scifact.zip", "w") as bundle:
        bundle.writestr("scifact/corpus.jsonl", "{}")
    monkeypatch.setattr(beir, "BASE_URL", mirror.as_uri())
    with pytest.raises(ValueError, match="Checksum mismatch"):
        beir.download("scifact", tmp_path / "out", attempts=1)
    assert not (tmp_path / "out" / "scifact").exists()


def test_run_dataset_scores_every_method(beir_dir, tmp_path):
    data = beir.load(beir_dir)
    output = run_dataset(data, METHODS, tmp_path, hashing_encoder(), overlap_scorer, log=lambda _: None)
    summary = output["summary"]
    assert summary["queries"] == 3 and summary["documents"] == 5
    assert set(summary["methods"]) == set(METHODS)
    for scores in summary["methods"].values():
        assert 0 <= scores["ndcg@10"] <= 1 and 0 <= scores["recall@100"] <= 1
        low, high = scores["ndcg@10_ci95"]
        assert low <= scores["ndcg@10"] <= high
    assert len(output["per_query"]) == 3 * len(METHODS)
    # The pump query should find the pump document with BM25.
    q1 = next(r for r in output["per_query"] if r["method"] == "bm25" and r["query"] == "q1")
    assert q1["ndcg@10"] == 1.0
    assert (tmp_path / "tiny-ce256-scores.jsonl").exists()


def test_query_never_retrieves_its_own_document(beir_dir, monkeypatch):
    import ei.benchmark as bench

    seen = {}
    original = bench._without_self

    def spy(ranking, qid):
        result = original(ranking, qid)
        seen.setdefault(qid, []).append([d for d, _ in result])
        return result

    monkeypatch.setattr(bench, "_without_self", spy)
    run_dataset(beir.load(beir_dir), ("bm25", "dense"), None, hashing_encoder(), None, log=lambda _: None)
    assert seen["q3"] and all("q3" not in ranking for ranking in seen["q3"])


def test_report_and_verify_round_trip(beir_dir, tmp_path, monkeypatch):
    import json

    from ei import report, verify
    from ei.benchmark import environment

    data = beir.load(beir_dir)
    output = run_dataset(data, ("bm25_nostem", "bm25"), None, None, None, log=lambda _: None)
    folder = tmp_path / "results" / "tiny"
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(output["summary"]))
    (folder / "per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in output["per_query"]))
    (folder / "environment.json").write_text(json.dumps(environment(256)))
    assert report.main(["--results", str(tmp_path / "results")]) == 0
    summary = (tmp_path / "results" / "summary.md").read_text()
    assert "BM25 (Porter stemming)" in summary and "| tiny |" in summary
    assert (tmp_path / "results" / "figures" / "quality_latency.png").stat().st_size > 0

    monkeypatch.setattr(verify, "download", lambda name, data_dir: beir_dir)
    monkeypatch.setattr(verify, "CHECKSUMS", {"tiny": "unused"})
    args = ["--results", str(tmp_path / "results"), "--dataset", "tiny", "--methods", "bm25"]
    assert verify.main(args) == 0
    metrics = json.loads((folder / "metrics.json").read_text())
    metrics["methods"]["bm25"]["ndcg@10"] += 0.1
    (folder / "metrics.json").write_text(json.dumps(metrics))
    assert verify.main(args) == 1
