"""Integration tests for the Compliance Intelligence Platform.

These tests assume Docker Compose services are running:
  - Qdrant on localhost:6333
  - ElasticSearch on localhost:9200
  - MLflow on localhost:5000

Tests are automatically skipped when services are unavailable.
Run with: pytest tests/test_pipeline.py -v
"""

import asyncio
import io
import os
import time
import uuid

import httpx
import pytest
import pytest_asyncio

# ── Service availability helpers ─────────────────────────────────────────────

def _services_available() -> bool:
    """Check if all required Docker Compose services are reachable."""
    import socket

    checks = [
        ("localhost", 6333),   # Qdrant
        ("localhost", 9200),   # ElasticSearch
        ("localhost", 5000),   # MLflow
        ("localhost", 8000),   # API
    ]
    for host, port in checks:
        try:
            with socket.create_connection((host, port), timeout=2):
                pass
        except OSError:
            return False
    return True


SERVICES_AVAILABLE = _services_available()
skip_if_no_services = pytest.mark.skipif(
    not SERVICES_AVAILABLE,
    reason="Docker Compose services not running (Qdrant/ES/MLflow/API on localhost)",
)

BASE_URL = "http://localhost:8000"

# Sample document used across tests
SAMPLE_TEXT = """
KYC Policy for High-Risk Clients v9.9

Section 1: Identification Requirements
All high-risk clients must provide government-issued photo identification and proof of address
dated within the last 90 days. Enhanced Due Diligence (EDD) procedures must be applied.

Section 2: Ongoing Monitoring
High-risk client accounts are subject to quarterly transaction reviews. Any transactions
exceeding $50,000 must trigger an automatic suspicious activity report (SAR) within 24 hours.

Section 3: Approval Authority
Onboarding of any high-risk client requires written approval from the Chief Compliance Officer
(CCO) or a designated Senior Compliance Officer. Approval must be documented in the client file.

Section 4: Record Retention
All KYC documentation for high-risk clients must be retained for a minimum of 7 years from
the date of the most recent transaction, as required by the Bank Secrecy Act.
"""


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def event_loop():
    """Provide a module-scoped event loop."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="module")
async def api_client():
    """Shared async HTTP client for the test module."""
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60.0) as client:
        yield client


# ── Test 1: Health check ──────────────────────────────────────────────────────

@skip_if_no_services
@pytest.mark.asyncio
async def test_health(api_client: httpx.AsyncClient):
    """GET /health should return 200 with status=ok."""
    response = await api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ── Test 2: Ingest a sample document ─────────────────────────────────────────

@skip_if_no_services
@pytest.mark.asyncio
async def test_ingest(api_client: httpx.AsyncClient):
    """POST /ingest with a small text file should store chunks in Qdrant and ES."""
    file_content = SAMPLE_TEXT.encode("utf-8")
    files = {"file": ("kyc_policy_v9.9.txt", io.BytesIO(file_content), "text/plain")}
    data = {"policy_version": "v9.9", "effective_date": "2024-01-01"}

    response = await api_client.post("/ingest", files=files, data=data)
    assert response.status_code == 200, response.text

    body = response.json()
    assert body["status"] == "ok"
    assert body["chunks_ingested"] > 0

    # Give ES time to make the doc searchable
    await asyncio.sleep(1.5)

    # Verify chunks appear in Qdrant
    from qdrant_client import AsyncQdrantClient
    qdrant = AsyncQdrantClient(host="localhost", port=6333)
    try:
        collection_info = await qdrant.get_collection("compliance_chunks")
        assert collection_info.points_count > 0, "No points found in Qdrant"
    finally:
        await qdrant.close()

    # Verify chunks appear in ElasticSearch
    from elasticsearch import AsyncElasticsearch
    es = AsyncElasticsearch(["http://localhost:9200"])
    try:
        result = await es.count(index="compliance_chunks")
        assert result["count"] > 0, "No documents found in ElasticSearch"
    finally:
        await es.close()


# ── Test 3: End-to-end query ──────────────────────────────────────────────────

@skip_if_no_services
@pytest.mark.asyncio
async def test_query_end_to_end(api_client: httpx.AsyncClient):
    """POST /query should return a valid QueryResponse schema with non-empty citations."""
    payload = {
        "query": "What are the KYC requirements for high-risk clients?",
        "top_k": 3,
    }
    response = await api_client.post("/query", json=payload)
    assert response.status_code == 200, response.text

    body = response.json()

    # Schema validation
    assert "answer" in body
    assert "citations" in body
    assert "retrieval_latency_ms" in body
    assert "generation_latency_ms" in body
    assert "faithfulness_score" in body

    assert isinstance(body["answer"], str)
    assert len(body["answer"]) > 0
    assert isinstance(body["citations"], list)
    assert len(body["citations"]) > 0, "Expected at least one citation"

    # Citation schema
    citation = body["citations"][0]
    assert "chunk_index" in citation
    assert "source_filename" in citation
    assert "policy_version" in citation
    assert "chunk_text" in citation

    # Latency fields should be positive numbers
    assert body["retrieval_latency_ms"] >= 0
    assert body["generation_latency_ms"] >= 0
    assert body["faithfulness_score"] in (0.0, 1.0)


# ── Test 4: Filter by policy_version ─────────────────────────────────────────

@skip_if_no_services
@pytest.mark.asyncio
async def test_filter_by_version(api_client: httpx.AsyncClient):
    """Querying with policy_version filter should only return matching-version citations."""
    payload = {
        "query": "What is the record retention requirement?",
        "top_k": 5,
        "filters": {"policy_version": "v9.9"},
    }
    response = await api_client.post("/query", json=payload)
    assert response.status_code == 200, response.text

    body = response.json()
    citations = body["citations"]

    # All returned citations should match the filtered version
    for citation in citations:
        assert citation["policy_version"] == "v9.9", (
            f"Expected version v9.9, got {citation['policy_version']!r}"
        )


# ── Test 5: MLflow logging ────────────────────────────────────────────────────

@skip_if_no_services
@pytest.mark.asyncio
async def test_mlflow_logging(api_client: httpx.AsyncClient):
    """After a query, an MLflow run should exist with expected parameters."""
    # Issue a query to trigger logging
    payload = {"query": "What approval is needed for high-risk client onboarding?", "top_k": 3}
    response = await api_client.post("/query", json=payload)
    assert response.status_code == 200, response.text

    # Allow MLflow a moment to persist the run
    await asyncio.sleep(1.0)

    # Query MLflow REST API for experiments
    mlflow_client = httpx.AsyncClient(base_url="http://localhost:5000", timeout=10.0)
    try:
        # Get the experiment
        exp_response = await mlflow_client.get(
            "/api/2.0/mlflow/experiments/get-by-name",
            params={"experiment_name": "compliance_rag_eval"},
        )
        assert exp_response.status_code == 200, (
            f"MLflow experiment not found: {exp_response.text}"
        )
        experiment = exp_response.json()["experiment"]
        experiment_id = experiment["experiment_id"]

        # Search for runs in this experiment
        runs_response = await mlflow_client.post(
            "/api/2.0/mlflow/runs/search",
            json={
                "experiment_ids": [experiment_id],
                "max_results": 5,
                "order_by": ["start_time DESC"],
            },
        )
        assert runs_response.status_code == 200
        runs = runs_response.json().get("runs", [])
        assert len(runs) > 0, "No MLflow runs found after query"

        # Verify the most recent run has expected metrics logged
        latest_run = runs[0]
        metric_keys = {m["key"] for m in latest_run.get("data", {}).get("metrics", [])}
        assert "retrieval_latency_ms" in metric_keys
        assert "generation_latency_ms" in metric_keys
        assert "total_latency_ms" in metric_keys
        assert "faithfulness_score" in metric_keys
        assert "num_chunks_retrieved" in metric_keys

    finally:
        await mlflow_client.aclose()
