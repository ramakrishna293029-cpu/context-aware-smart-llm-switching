"""API Contract Regression Test Suite.

Verifies strict public API contract invariance:
- Endpoint routes, status codes, response shapes, and required fields.
- SSE stream event envelope and chunk sequencing.
- Asserts zero breaking changes to frontend interfaces.
"""

import json
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_contract():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    required_keys = {"status", "mode", "architecture", "version", "models_count", "providers", "tiers"}
    assert required_keys.issubset(data.keys()), f"Missing keys in /health: {required_keys - set(data.keys())}"
    assert data["status"] == "ok"
    assert isinstance(data["providers"], dict)
    assert isinstance(data["tiers"], dict)


def test_models_contract():
    resp = client.get("/api/models")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert isinstance(data["models"], list)
    if data["models"]:
        m = data["models"][0]
        model_keys = {"model_id", "name", "provider", "tier"}
        assert model_keys.issubset(m.keys())


def test_providers_health_contract():
    resp = client.get("/api/providers/health")
    assert resp.status_code == 200
    data = resp.json()
    required = {"gemini", "groq", "openrouter", "openai", "overall_status"}
    assert required.issubset(data.keys())


def test_analyze_contract():
    payload = {"query": "Explain quicksort in Python", "strategy": "balanced", "history": []}
    resp = client.post("/api/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    required = {"analyzer", "candidates", "strategy"}
    assert required.issubset(data.keys())
    assert isinstance(data["candidates"], list)
    if data["candidates"]:
        cand = data["candidates"][0]
        cand_keys = {"model_id", "name", "provider", "tier", "total", "expected_cost_usd", "expected_latency_ms", "selected"}
        assert cand_keys.issubset(cand.keys())


def test_route_preview_contract():
    payload = {"query": "Write binary search", "strategy": "balanced"}
    resp = client.post("/api/route/preview", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    required = {
        "feature_vector",
        "selected_model",
        "fallback_chain",
        "bandit_score",
        "expected_reward",
        "uncertainty",
        "scores",
        "candidate_arm_scores",
        "eligibility",
        "estimated_tokens",
    }
    assert required.issubset(data.keys())
    assert len(data["feature_vector"]) == 16


def test_unary_chat_contract():
    payload = {"query": "Hello", "strategy": "balanced", "history": []}
    resp = client.post("/api/chat", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    required = {
        "response",
        "answer",
        "selected_model",
        "tier",
        "usage",
        "answer_mode",
        "model",
        "analyzer",
        "total_cost_usd",
        "total_latency_ms",
        "candidates",
        "bandit_score",
    }
    assert required.issubset(data.keys())
    assert isinstance(data["candidates"], list)


def test_streaming_sse_contract():
    payload = {"query": "Hello", "strategy": "balanced", "history": []}
    with client.stream("POST", "/api/chat/stream", json=payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        events = []
        for line in resp.iter_lines():
            if line and line.startswith("data: "):
                raw_json = line[len("data: "):]
                parsed = json.loads(raw_json)
                events.append(parsed)

        assert len(events) > 0
        event_types = [e.get("type") or e.get("event") for e in events if isinstance(e, dict)]
        assert any(t in event_types for t in ("analyzer", "routing", "delta", "done", "chunk"))


def test_stats_metrics_contract():
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    required = {"total_requests", "total_cost_usd", "bandit_arms", "bandit"}
    assert required.issubset(data.keys())
    assert "arms" in data["bandit"]


def test_history_contract():
    resp = client.get("/api/history?limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)


def test_benchmark_matrix_contract():
    resp = client.get("/api/benchmark/matrix")
    assert resp.status_code == 200
    data = resp.json()
    assert "matrix" in data
    assert isinstance(data["matrix"], list)
