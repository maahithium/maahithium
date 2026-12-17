# Hybrid retrieval, evaluated on BEIR

This project is a search engine that combines BM25 keyword search with dense embeddings, plus an optional cross-encoder re-ranker. I evaluated it on four public BEIR test sets: 2,677 queries over 75,128 documents in total. It includes a FastAPI service and a Docker image, and it runs on CPU only.

Every number below comes from the committed files in [`results/`](results/). CI recomputes the BM25, dense and hybrid scores on SciFact and fails if they differ from the committed values.

## Results

nDCG@10, the main BEIR metric, on each test set (higher is better):

| Method | SciFact | NFCorpus | FiQA-2018 | ArguAna |
|---|---|---|---|---|
| *Published: BM25, BEIR paper* | *0.665* | *0.325* | *0.236* | *0.315* |
| *Published: BM25 + cross-encoder, BEIR paper* | *0.688* | *0.350* | *0.347* | *0.311* |
| BM25, no stemming | 0.669 | 0.308 | 0.235 | 0.426 |
| BM25 (Porter stemming) | 0.687 | 0.322 | 0.250 | 0.432 |
| Dense (all-MiniLM-L6-v2) | 0.648 | 0.319 | **0.369** | 0.499 |
| **Hybrid: reciprocal-rank fusion of BM25 + dense** | **0.717** | **0.356** | 0.367 | **0.511** |
| BM25 + cross-encoder re-ranking | 0.680 | 0.349 | 0.344 | 0.473 |
| Hybrid + cross-encoder re-ranking | 0.682 | 0.351 | 0.366 | 0.468 |

Median CPU latency per query, in milliseconds, on an 8-core machine:

| Method | SciFact | NFCorpus | FiQA-2018 | ArguAna |
|---|---|---|---|---|
| BM25 (Porter stemming) | 10 | 1 | 93 | 93 |
| Dense | 10 | 7 | 17 | 26 |
| Hybrid | 20 | 9 | 110 | 119 |
| Hybrid + cross-encoder | 1,594 | 1,527 | 1,323 | 1,812 |

![nDCG@10 against median latency for each method and dataset](results/figures/quality_latency.png)

Hybrid search (the star) is the best method, or within 0.002 of it, on every dataset at 9–119 ms per query. The cross-encoder variants take 0.9–1.8 s per query.

The full report is in [`results/summary.md`](results/summary.md). It adds Recall@100, 95% bootstrap confidence intervals, paired permutation tests and 95th-percentile latencies.

### Findings

1. **Hybrid search beats BM25 on all four datasets.** The gain in nDCG@10 is +0.030 to +0.117, and every paired permutation test gives p ≤ 0.015.
   - Hybrid also beats dense retrieval on SciFact (+0.068) and NFCorpus (+0.038), with p < 0.001.
   - On FiQA and ArguAna the difference from dense is within noise (−0.002 and +0.012).
   - Hybrid is never significantly worse than either input.
2. **Neither BM25 nor dense retrieval wins everywhere.** BM25 is better on SciFact. Dense is much better on FiQA and ArguAna, where queries and relevant documents share fewer exact words (see the FiQA caveat under [Limitations](#limitations)). Fusing their ranks avoids having to choose one per domain.
3. **The cross-encoder helps BM25 but not hybrid search.** Re-ranking BM25's top 100 adds +0.027 to +0.094 on NFCorpus, FiQA and ArguAna. On NFCorpus and FiQA this matches the BEIR paper to within 0.003. Re-ranking the hybrid list, though, lowers nDCG@10 on ArguAna (−0.043, p < 0.001) and SciFact (−0.035, p = 0.020), and it makes each query 12 to 174 times slower. On this hardware and these datasets, I would ship hybrid search without the re-ranker.
4. **Truncating the re-ranker input costs accuracy on long documents.** I capped query + document at 256 tokens to halve CPU cost. A SciFact rerun at 512 tokens raises BM25 + cross-encoder from 0.680 to 0.687 ([`results/ablations/`](results/ablations/)).
5. **Porter stemming helps BM25 on every dataset,** by +0.006 to +0.017.

### Comparison with published BM25

On NFCorpus, SciFact and FiQA, my SQLite FTS5 BM25 is within 0.022 of the BEIR paper's numbers. On ArguAna it scores 0.432, well above the BEIR paper's 0.315. That BEIR figure is known to be low: Pyserini's BM25 gets 0.397 to 0.414 depending on field handling ([Kamalloo et al., 2024, Table 3](https://cs.uwaterloo.ca/~jimmylin/publications/Kamalloo_etal_SIGIR2024.pdf)). As in BEIR, a query never retrieves its own document. This matters for ArguAna, where every query is also a corpus document, and a unit test covers it.

## How it works

- **BM25.** SQLite FTS5 with the Porter stemmer, indexing title and text as two columns (`ei/lexical.py`). All query input is reduced to alphanumeric terms before it reaches FTS5, so user text cannot change the query syntax.
- **Dense.** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0), pinned to a Hugging Face revision. Search is an exact inner product over normalised vectors (`ei/dense.py`).
- **Hybrid.** Reciprocal-rank fusion with k = 60 over each method's top 100 (`ei/fusion.py`). It uses ranks only, so BM25 scores and cosine similarities need no calibration.
- **Re-ranking.** [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) scores the top 100 candidates. Scores are cached to disk, so interrupted runs resume and the two candidate lists share work.
- **Metrics.** nDCG@10, Recall@100 and MRR@10 (`ei/metrics.py`). Unit tests check them against `pytrec_eval`, the reference implementation, on random runs. Differences between methods are tested with a paired sign-flip permutation test. Confidence intervals are percentile bootstraps over queries.
- **Quote selection (optional).** `ei/quotes.py` asks a local llama.cpp server to pick verbatim quotes from the results. Every quote is checked as an exact substring of a passage it was shown, and invalid output is dropped. This step is not part of the benchmark.

### A performance bug found along the way

In the first full run, dense queries took a median of 127 to 143 ms. Encoding a query on its own took 6 ms. The cause was NumPy's OpenBLAS threads, which kept spinning after each similarity search and starved PyTorch's threads during the next encode. Limiting BLAS to one thread with `threadpoolctl` brought dense latency down to 7–26 ms. Re-ranker throughput did not change.

## Reproduce

```sh
cd flagships/engineering-intelligence
python -m pip install -r requirements-bench.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest                                    # 33 tests
python -m ei.benchmark --data-dir data --out results --cache-dir cache
python -m ei.report --results results               # rewrites results/summary.md
python -m ei.verify --data-dir data --dataset scifact --methods bm25_nostem bm25 dense hybrid
```

Datasets are downloaded from the BEIR mirror and checked against pinned SHA-256 hashes (`ei/beir.py`). BM25 and dense retrieval for all four datasets take about 15 minutes on 8 CPU cores. Cross-encoder re-ranking takes about 1.5 hours, mostly on ArguAna's 1,406 long queries. The score cache lets a run stop and resume.

## Run the API

```sh
python -m pip install -r requirements.txt
uvicorn ei.api:app --port 8000          # BM25 over a 12-document fictional fixture
EI_CORPUS=data/scifact/corpus.jsonl EI_DENSE=1 uvicorn ei.api:app --port 8000   # hybrid over SciFact
```

`POST /search` takes `{"query": "...", "mode": "bm25" | "dense" | "hybrid", "k": 5}`. The Docker image (`docker build -t ei .`) serves BM25 only and runs as a non-root user. There is no authentication, so keep the API on localhost.

## Limitations

- Each dataset has 300 to 1,406 test queries. The NFCorpus and SciFact confidence intervals span about ±0.04, so differences smaller than that need the paired tests to interpret.
- There was no hyperparameter tuning (BM25 parameters, RRF k, candidate depth). These are standard defaults.
- **Possible training overlap on FiQA.** The dense model's fine-tuning data includes about 90,000 pairs from money.stackexchange.com ([`data_config.json`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/data_config.json) at the pinned revision). FiQA's corpus is Stack Exchange posts on investment ([BEIR paper](https://arxiv.org/abs/2104.08663), appendix D). Dense retrieval's +0.119 nDCG@10 lead over BM25 on FiQA may therefore partly reflect exposure to that forum rather than zero-shot generalisation. The BEIR relevance judgements themselves are not in the training data.
- The dense model and re-ranker are small CPU models. Larger models score higher on BEIR but would change the latency trade-off.
- BM25 over 57k FiQA documents takes about 90 ms per query, because FTS5 scores every document that matches any query term. A dedicated engine with dynamic pruning (Lucene, Tantivy) would be faster.
