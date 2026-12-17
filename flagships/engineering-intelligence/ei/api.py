"""Search API over a document collection.

    uvicorn ei.api:app --port 8000

Environment variables:
- ``EI_CORPUS``: a BEIR-style corpus.jsonl to serve. Defaults to a small fictional fixture.
- ``EI_DENSE=1``: also load the dense encoder, enabling ``dense`` and ``hybrid`` modes.
- ``EI_LOCAL_MODEL_PORT``: port of a local OpenAI-compatible server for quote selection.

There is no authentication. The API is meant for local use only.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .dense import DenseIndex, doc_text
from .fusion import reciprocal_rank_fusion
from .lexical import BM25Index
from .quotes import select_local, validate

HERE = Path(__file__).resolve().parent


def load_corpus(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        records = json.loads((HERE / "fixture_corpus.json").read_text())
        return {r["id"]: {"title": r["title"], "text": r["text"]} for r in records}
    corpus = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            corpus[str(row["_id"])] = {"title": row.get("title") or "", "text": row.get("text") or ""}
    return corpus


class Searcher:
    def __init__(self, corpus: dict[str, dict[str, str]], encoder=None):
        self.corpus = corpus
        self.bm25 = BM25Index((d, v["title"], v["text"]) for d, v in corpus.items())
        self.encoder = encoder
        self.dense = (
            DenseIndex.build(list(corpus), [doc_text(v["title"], v["text"]) for v in corpus.values()], encoder)
            if encoder
            else None
        )

    def search(self, query: str, mode: str, k: int) -> list[dict]:
        if mode in ("dense", "hybrid") and self.dense is None:
            raise ValueError(f"Mode {mode!r} needs EI_DENSE=1")
        if mode == "bm25":
            ranking = self.bm25.search(query, k)
        elif mode == "dense":
            ranking = self.dense.search(self.encoder([query]), k)[0]
        else:
            ranking = reciprocal_rank_fusion(
                [self.bm25.search(query, 100), self.dense.search(self.encoder([query]), 100)[0]], depth=k
            )
        return [{"id": d, "score": round(s, 4), **self.corpus[d]} for d, s in ranking[:k]]

    def close(self) -> None:
        self.bm25.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    encoder = None
    if os.getenv("EI_DENSE") == "1":
        from .benchmark import DENSE_MODEL
        from .dense import sentence_transformer

        encoder = sentence_transformer(*DENSE_MODEL)
    corpus_path = os.getenv("EI_CORPUS")
    app.state.searcher = Searcher(load_corpus(Path(corpus_path) if corpus_path else None), encoder)
    port = os.getenv("EI_LOCAL_MODEL_PORT")
    app.state.selector = (lambda q, p: select_local(q, p, int(port))) if port else None
    try:
        yield
    finally:
        app.state.searcher.close()


app = FastAPI(title="Hybrid retrieval", lifespan=lifespan)


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    mode: Literal["bm25", "dense", "hybrid"] = "bm25"
    k: int = Field(default=5, ge=1, le=20, strict=True)


@app.get("/health")
def health(request: Request):
    searcher = request.app.state.searcher
    return {
        "status": "ok",
        "documents": len(searcher.corpus),
        "dense_enabled": searcher.dense is not None,
        "quote_model_enabled": request.app.state.selector is not None,
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return (HERE / "index.html").read_text()


@app.post("/search")
def search(q: Query, request: Request):
    try:
        passages = request.app.state.searcher.search(q.query, q.mode, q.k)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    selector = request.app.state.selector
    if not passages:
        return {"status": "no_results", "passages": [], "quotes": []}
    if selector is None:
        return {"status": "retrieval_only", "passages": passages, "quotes": []}
    try:
        quotes = validate(json.dumps({"quotes": selector(q.query, passages)}), passages)
    except Exception:  # the model is optional; never fail the search because of it
        return {"status": "model_unavailable", "passages": passages, "quotes": []}
    return {"status": "selected_quotes" if quotes else "no_valid_quotes", "passages": passages, "quotes": quotes}
