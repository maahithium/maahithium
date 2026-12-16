"""Evaluate BM25, dense, hybrid and cross-encoder re-ranking on BEIR datasets.

python -m ei.benchmark --data-dir data --datasets scifact nfcorpus --out results
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .beir import CHECKSUMS, Dataset, download, load
from .dense import DenseIndex, doc_text, sentence_transformer
from .fusion import ScoreCache, cross_encoder, reciprocal_rank_fusion, rerank
from .lexical import BM25Index
from .metrics import bootstrap_ci, mean_scores, per_query

# Pinned Hugging Face revisions, both Apache-2.0.
DENSE_MODEL = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
RERANK_MODEL = ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
METHODS = ("bm25_nostem", "bm25", "dense", "hybrid", "bm25+ce", "hybrid+ce")
DEPTH = 100  # documents retrieved per query, and re-ranked by the cross-encoder
RERANK_MAX_TOKENS = 256  # query + document; halves CPU cost compared with 512
LATENCY_SAMPLE = 30  # queries timed per re-ranking method


def _without_self(ranking, qid):
    """BEIR ignores a retrieved document whose id equals the query id
    (ArguAna queries are themselves corpus documents)."""
    return [(d, s) for d, s in ranking if d != qid][:DEPTH]


def _latency(samples: list[float]) -> dict[str, float]:
    ms = np.asarray(samples) * 1000
    return {"p50_ms": round(float(np.median(ms)), 2), "p95_ms": round(float(np.percentile(ms, 95)), 2)}


def run_dataset(
    data: Dataset,
    methods,
    cache_dir: Path | None,
    encoder=None,
    scorer=None,
    log=print,
    rerank_tokens=RERANK_MAX_TOKENS,
) -> dict:
    qids = sorted(data.queries)
    docs = [(d, v["title"], v["text"]) for d, v in data.corpus.items()]
    runs: dict[str, dict[str, list[tuple[str, float]]]] = {}
    timing: dict[str, list[float]] = {}

    def lexical(name, tokenizer):
        start = time.perf_counter()
        index = BM25Index(docs, tokenizer=tokenizer)
        log(f"  {name}: indexed {index.size} docs in {time.perf_counter() - start:.1f}s")
        runs[name], timing[name] = {}, []
        for qid in qids:
            t0 = time.perf_counter()
            runs[name][qid] = _without_self(index.search(data.queries[qid], DEPTH + 1), qid)
            timing[name].append(time.perf_counter() - t0)
        index.close()

    if "bm25_nostem" in methods:
        lexical("bm25_nostem", "unicode61 remove_diacritics 2")
    if {"bm25", "hybrid", "bm25+ce", "hybrid+ce"} & set(methods):
        lexical("bm25", "porter unicode61 remove_diacritics 2")

    if {"dense", "hybrid", "hybrid+ce"} & set(methods):
        start = time.perf_counter()
        cache = cache_dir / f"{data.name}-minilm.npy" if cache_dir else None
        ids = [d for d, _, _ in docs]
        index = DenseIndex.build(ids, [doc_text(t, x) for _, t, x in docs], encoder, cache=cache)
        log(f"  dense: corpus vectors ready in {time.perf_counter() - start:.1f}s")
        runs["dense"], timing["dense"] = {}, []
        for qid in qids:
            t0 = time.perf_counter()
            vector = encoder([data.queries[qid]])
            runs["dense"][qid] = _without_self(index.search(vector, DEPTH + 1)[0], qid)
            timing["dense"].append(time.perf_counter() - t0)

    if {"hybrid", "hybrid+ce"} & set(methods):
        runs["hybrid"], timing["hybrid"] = {}, []
        for i, qid in enumerate(qids):
            t0 = time.perf_counter()
            runs["hybrid"][qid] = reciprocal_rank_fusion([runs["bm25"][qid], runs["dense"][qid]], depth=DEPTH)
            # Latency of a hybrid query is both retrievals plus the fusion.
            timing["hybrid"].append(time.perf_counter() - t0 + timing["bm25"][i] + timing["dense"][i])

    texts = {d: doc_text(v["title"], v["text"]) for d, v in data.corpus.items()}
    rerank_pairs = [(n, b) for n, b in (("bm25+ce", "bm25"), ("hybrid+ce", "hybrid")) if n in methods]
    if rerank_pairs:
        cache = ScoreCache(scorer, cache_dir / f"{data.name}-ce{rerank_tokens}-scores.jsonl" if cache_dir else None)
        start = time.perf_counter()
        for name, _ in rerank_pairs:
            runs[name], timing[name] = {}, []
        for n, qid in enumerate(qids, start=1):
            # Score the union of both candidate lists once, so the two methods share work.
            candidates = [d for _, base in rerank_pairs for d, _ in runs[base][qid][:DEPTH]]
            scores, _ = cache.get(qid, data.queries[qid], candidates, texts)
            for name, base in rerank_pairs:
                runs[name][qid] = rerank(runs[base][qid], scores, depth=DEPTH)
            if n % 100 == 0:
                log(f"  re-ranked {n}/{len(qids)} queries ({time.perf_counter() - start:.0f}s)")
        cache.close()
        # Latency on a fixed sample, always scored fresh so the cache cannot hide the cost.
        for name, base in rerank_pairs:
            for i, qid in enumerate(qids[:LATENCY_SAMPLE]):
                t0 = time.perf_counter()
                scorer(data.queries[qid], [texts[d] for d, _ in runs[base][qid][:DEPTH]])
                timing[name].append(time.perf_counter() - t0 + timing[base][i])

    result = {"dataset": data.name, "documents": len(data.corpus), "queries": len(qids), "methods": {}}
    per_query_rows = []
    for name in methods:
        scores = per_query({q: [d for d, _ in r] for q, r in runs[name].items()}, data.qrels)
        means = mean_scores(scores)
        ndcg = [scores[q]["ndcg@10"] for q in qids]
        result["methods"][name] = {
            **{k: round(v, 4) for k, v in means.items()},
            "ndcg@10_ci95": [round(v, 4) for v in bootstrap_ci(ndcg)],
            "latency": _latency(timing[name]),
        }
        per_query_rows += [{"method": name, "query": q, **{k: round(v, 4) for k, v in scores[q].items()}} for q in qids]
        log(f"  {name:12s} nDCG@10={means['ndcg@10']:.4f} R@100={means['recall@100']:.4f}")
    return {"summary": result, "per_query": per_query_rows}


def environment(rerank_tokens: int) -> dict:
    import sentence_transformers
    import torch

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "ei": __version__,
        "git_commit": commit,
        "command": " ".join(["python", "-m", "ei.benchmark", *sys.argv[1:]]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "sentence_transformers": sentence_transformers.__version__,
        "sqlite": __import__("sqlite3").sqlite_version,
        "dense_model": {"name": DENSE_MODEL[0], "revision": DENSE_MODEL[1]},
        "rerank_model": {"name": RERANK_MODEL[0], "revision": RERANK_MODEL[1]},
        "depth": DEPTH,
        "rerank_max_tokens": rerank_tokens,
        "latency_sample_queries": LATENCY_SAMPLE,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", default=sorted(CHECKSUMS), choices=sorted(CHECKSUMS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, help="reuse corpus embeddings between runs")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rerank-max-tokens", type=int, default=RERANK_MAX_TOKENS)
    args = parser.parse_args(argv)

    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(args.threads)
    # NumPy's OpenBLAS threads keep spinning after each similarity search and
    # starve PyTorch's encoder threads (measured: 118 ms vs 7.5 ms per query
    # encoding). The query-by-corpus product is small, so one BLAS thread is enough.
    threadpool_limits(1, user_api="blas")
    needs_dense = {"dense", "hybrid", "hybrid+ce"} & set(args.methods)
    needs_ce = {"bm25+ce", "hybrid+ce"} & set(args.methods)
    encoder = sentence_transformer(*DENSE_MODEL) if needs_dense else None
    scorer = cross_encoder(*RERANK_MODEL, batch_size=16, max_length=args.rerank_max_tokens) if needs_ce else None
    for name in args.datasets:
        print(f"{name}:", flush=True)
        data = load(download(name, args.data_dir))
        output = run_dataset(
            data, args.methods, args.cache_dir, encoder, scorer, lambda m: print(m, flush=True), args.rerank_max_tokens
        )
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metrics.json").write_text(json.dumps(output["summary"], indent=2) + "\n")
        with open(folder / "per_query.jsonl", "w") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in output["per_query"])
        (folder / "environment.json").write_text(json.dumps(environment(args.rerank_max_tokens), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
