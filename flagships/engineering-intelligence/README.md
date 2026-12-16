# Engineering Intelligence

A local engineering evidence-retrieval and model-assisted question-answering prototype. All included documents are **fictional, authored development fixtures**, not operating instructions. The first version is deliberately small enough to inspect and evaluate without paid services.

## Architecture
- SQLite FTS5 BM25 lexical retrieval, sparse TF-IDF cosine baseline, reciprocal-rank fusion.
- Optional offline Sentence Transformers dense embeddings. Hybrid uses BM25 + dense when configured; otherwise BM25 + TF-IDF (not neural semantic search).
- Optional local llama.cpp OpenAI-compatible endpoint selects exact quotations with source IDs. Every quote is checked against retrieved text; invalid outputs abstain. Exact quotation validation does not prove relevance, completeness or factual truth.
- FastAPI API, simple browser interface, container recipe, evaluation and unit tests.

## Run
Python 3.12. From this directory:
```sh
python -m pip install -r requirements.txt
python -m unittest discover -s . -p 'test_*.py' -v
python evaluate.py
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/ or /docs. No paid model required. To use a local embedding model, install sentence-transformers separately, obtain a compatible model with suitable licence, then set EI_MODEL_PATH to its local directory. The adapter uses local_files_only and disables remote model code. To enable model-assisted quote selection, run your own compatible llama.cpp server on loopback and set EI_LOCAL_MODEL_PORT to its port (e.g. 18080). No model weights are distributed. Without the server the API returns retrieval results, not generated answers.

## Container
```sh
docker build -t engineering-intelligence .
docker run --rm -p 127.0.0.1:8000:8000 engineering-intelligence
```
The container defaults to retrieval-only. Its loopback is not the host's loopback. No public deployment, upload or user authentication is implemented.

## Evaluation and limits
16 authored development questions (14 answerable, 2 unrelated); report recall@3, truncated reciprocal rank, no-hit rate on unrelated queries and median retrieval latency. The dataset is not held out, and the tiny corpus is not a production benchmark. Neural embedding and live model evaluation require local weights and have not been claimed by unit tests. No arbitrary document upload, PostgreSQL/pgvector, user management, or external cloud deployment in this first version. Next: labelled held-out real public-document evaluation, real local model comparisons, ingestion, persistence and authentication.

References: [Sentence Transformers model API](https://sbert.net/docs/package_reference/sentence_transformer/model.html), [FastAPI containers](https://fastapi.tiangolo.com/deployment/docker/).

The initial lexical evaluation deliberately retains an unrelated query containing a shared corpus term. A lexical hit does not establish answerability; without a model the system returns evidence candidates only. The no-hit rate therefore need not equal 100%. Future work must evaluate answerability and relevance independently, on held-out examples.
