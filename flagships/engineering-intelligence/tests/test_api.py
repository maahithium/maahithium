import json

import pytest
from fastapi.testclient import TestClient

from ei import api
from ei.quotes import validate

QUESTION = "temperature sensor measurement uncertainty"
QUOTE = "plus or minus 0.4 degrees Celsius"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("EI_DENSE", raising=False)
    monkeypatch.delenv("EI_CORPUS", raising=False)
    monkeypatch.delenv("EI_LOCAL_MODEL_PORT", raising=False)
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_reports_loaded_fixture(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "documents": 12, "dense_enabled": False, "quote_model_enabled": False}


def test_bm25_search_returns_cited_passages(client):
    body = client.post("/search", json={"query": QUESTION, "k": 2}).json()
    assert body["status"] == "retrieval_only"
    assert body["passages"][0]["id"] == "T01" and len(body["passages"]) == 2


def test_unknown_terms_return_no_results(client):
    assert client.post("/search", json={"query": "zebra okapi"}).json()["status"] == "no_results"


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "x" * 501},
        {"query": "pump", "k": 0},
        {"query": "pump", "k": "3"},
        {"query": "pump", "mode": "tfidf"},
    ],
)
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/search", json=payload).status_code == 422


def test_dense_mode_needs_encoder(client):
    response = client.post("/search", json={"query": "pump", "mode": "hybrid"})
    assert response.status_code == 400 and "EI_DENSE" in response.json()["detail"]


def test_quote_selector_output_is_checked_against_passages(client):
    client.app.state.selector = lambda q, p: [{"id": "T01", "quote": QUOTE}]
    assert client.post("/search", json={"query": QUESTION}).json()["status"] == "selected_quotes"
    client.app.state.selector = lambda q, p: [{"id": "T01", "quote": "plus or minus 99 degrees Celsius"}]
    assert client.post("/search", json={"query": QUESTION}).json()["status"] == "no_valid_quotes"

    def broken(q, p):
        raise ConnectionError

    client.app.state.selector = broken
    assert client.post("/search", json={"query": QUESTION}).json()["status"] == "model_unavailable"


def test_validate_rejects_malformed_or_fabricated_quotes():
    passages = [{"id": "T01", "text": f"Uncertainty is {QUOTE}."}]
    good = {"id": "T01", "quote": QUOTE}
    assert validate(json.dumps({"quotes": [good, good]}), passages) == [good]
    for bad in (
        "not json",
        json.dumps({"quotes": [good], "extra": 1}),
        json.dumps({"quotes": [{"id": "FAKE", "quote": QUOTE}]}),
        json.dumps({"quotes": [{"id": "T01", "quote": "short"}]}),
        json.dumps({"quotes": [good] * 4}),
    ):
        assert validate(bad, passages) == []
