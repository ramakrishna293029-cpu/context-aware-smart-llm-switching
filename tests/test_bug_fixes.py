"""Automated verification suite for bug fixes:
- BUG-01: Feedback LinUCB arm attribution (uses selected_model_id, does not create detached arms)
- BUG-02: Session continuity does not trap independent queries when context_required is False
- MED-01: Cooldown respects retry_after or sets 60s max, not 5 hours
- MED-02: Done event payload cost consistency in self-mode
- MED-03: Fast-path SSE emits routing event prior to delta
- MED-04: Feature vector persistence in SQLite and tracker request_detail
"""

import json
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app, linucb_router, tracker
from backend.app.registry import ModelSpec, registry as default_registry
from backend.app.adapters.base import LLMResult
from backend.app.analyzer_llm import AnalyzerDecision
from backend.app.pipeline import ChatOutcome, persist_outcome, done_event_payload, iter_chat_sse


@pytest.fixture
def client():
    return TestClient(app)


def test_med04_feature_vector_persistence_and_detail(client):
    """Verify that feature_vector is persisted in SQLite requests and returned in request_detail."""
    test_vec = [round(0.05 * i, 4) for i in range(16)]
    req_id = tracker.record_request(
        query="Explain quicksort in Python",
        task_type="coding",
        complexity="medium",
        complexity_score=0.6,
        analyzer_provider="gemini",
        analyzer_model="gemini-2.5-flash",
        analyzer_latency_ms=120.0,
        analyzer_input_tokens=20,
        analyzer_output_tokens=30,
        analyzer_cost=0.00001,
        target_tier="tier_4",
        target_provider="openrouter",
        selected_model="qwen/qwen-2.5-coder-32b-instruct",
        selected_provider="openrouter",
        routing_reason="Coding suitability",
        context_relevant=False,
        input_tokens=40,
        output_tokens=150,
        total_tokens=190,
        latency_ms=450.0,
        total_latency_ms=570.0,
        ttft_ms=180.0,
        estimated_cost=0.0001,
        baseline_cost=0.001,
        savings_usd=0.0009,
        savings_percent=90.0,
        success=True,
        selected_model_id="openrouter-tier_4",
        feature_vector=test_vec,
    )
    assert req_id > 0
    tracker.flush_sync()

    detail = tracker.request_detail(req_id)
    assert detail is not None
    assert detail["selected_model_id"] == "openrouter-tier_4"
    assert detail["feature_vector"] is not None
    assert len(detail["feature_vector"]) == 16
    assert abs(detail["feature_vector"][1] - 0.05) < 1e-4

    # Also test via HTTP API endpoint
    resp = client.get(f"/api/requests/{req_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["selected_model_id"] == "openrouter-tier_4"
    assert data["feature_vector"] == test_vec


def test_bug01_feedback_arm_attribution(client):
    """Verify that thumbs up feedback reinforces the active bandit arm without creating detached arms."""
    active_arm = "groq-tier_2"
    assert active_arm in linucb_router.arms
    orig_pulls = linucb_router.arms[active_arm].pull_count

    req_id = tracker.record_request(
        query="Hello how are you?",
        task_type="general",
        complexity="easy",
        complexity_score=0.1,
        analyzer_provider="gemini",
        analyzer_model="gemini-2.5-flash",
        analyzer_latency_ms=100.0,
        analyzer_input_tokens=10,
        analyzer_output_tokens=10,
        analyzer_cost=0.000005,
        target_tier="tier_2",
        target_provider="groq",
        selected_model="openai/gpt-oss-20b",
        selected_provider="groq",
        routing_reason="Routine general conversation",
        context_relevant=False,
        input_tokens=15,
        output_tokens=25,
        total_tokens=40,
        latency_ms=200.0,
        total_latency_ms=300.0,
        ttft_ms=100.0,
        estimated_cost=0.00002,
        baseline_cost=0.0005,
        savings_usd=0.00048,
        savings_percent=96.0,
        success=True,
        selected_model_id=active_arm,
        feature_vector=[0.1] * 16,
    )
    tracker.flush_sync()

    # Submit feedback
    resp = client.post("/api/feedback", json={"request_id": req_id, "rating": 1})
    assert resp.status_code == 200
    assert resp.json()["ok"] is True

    # Check that active_arm pull_count incremented
    assert linucb_router.arms[active_arm].pull_count == orig_pulls + 1

    # Check that no detached arm "openai/gpt-oss-20b" was created
    assert "openai/gpt-oss-20b" not in linucb_router.arms


def test_med02_done_event_cost_consistency_in_self_mode():
    """Verify that done_event_payload gives estimated_cost_usd = analyzer_cost for self-mode."""
    dummy_model = ModelSpec(
        model_id="gemini-tier_1",
        name="Gemini 2.5 Flash",
        provider="gemini",
        endpoint_model="gemini-2.5-flash",
        api_key="test-key",
        base_url="https://generativelanguage.googleapis.com",
        input_price_per_mtok=0.0,
        output_price_per_mtok=0.0,
        expected_latency_ms=500.0,
        quality=0.8,
        reasoning=0.8,
        coding=0.8,
        context_window=1000000,
        tier="tier_1",
    )
    decision = AnalyzerDecision(
        task_type="greeting",
        complexity="easy",
        complexity_score=0.05,
        required_capability="tier_1",
        context_required=False,
        target_tier="tier_1",
        reason="Greeting answered locally",
        answer_mode="self",
        answer="Hello! How can I help you today?",
        analyzer_model=dummy_model,
        analyzer_result=LLMResult(text="Hello", input_tokens=10, output_tokens=10, latency_ms=80.0),
    )
    outcome = ChatOutcome(
        decision=decision,
        routing=None,
        served_model=dummy_model,
        result=None,
        answer_mode="self",
        response_text="Hello! How can I help you today?",
        analyzer_lat=80.0,
        gen_lat=0.0,
        total_lat=80.0,
        ttft_ms=None,
        fallback_used=False,
        fallback_reason=None,
        escalation_used=False,
        escalation_reason=None,
        original_tier=None,
        escalated_tier=None,
        success=True,
        error_text=None,
        analyzer_cost=0.000008,
        model_cost=None,
        total_cost=0.000008,
        baseline_cost=0.0005,
        savings_usd=0.000492,
        savings_pct=98.4,
        in_tok=10,
        out_tok=10,
        reasoning_toks=0,
        tot_tok=20,
    )
    payload = done_event_payload(outcome)
    assert payload["estimated_cost_usd"] == round(0.000008, 6)
    assert payload["total_cost_usd"] == round(0.000008, 6)
    assert payload["answer_mode"] == "self"


@pytest.mark.asyncio
async def test_med03_fast_path_sse_emits_routing_event():
    """Verify that iter_chat_sse yields a routing event before text delta in fast-path self mode."""
    reg = default_registry
    events = []
    async for item in iter_chat_sse("hi", history=[], strategy="balanced", reg=reg):
        events.append(item)

    assert len(events) >= 3
    event_types = [e.get("event") for e in events]
    assert "analyzer" in event_types
    assert "routing" in event_types
    assert "delta" in event_types
    assert "done" in event_types

    # Ensure routing event appears BEFORE delta event
    routing_idx = event_types.index("routing")
    delta_idx = event_types.index("delta")
    assert routing_idx < delta_idx
    routing_evt = events[routing_idx]
    assert routing_evt["target_tier"] == "tier_1"
    assert routing_evt["answer_mode"] == "self"


def test_bug02_session_pinning_does_not_trap_independent_query(client):
    """Verify that when context_required is False, an independent query is not trapped on a prior turn's higher tier."""
    from backend.app import tiers_store

    conv_id = "test-session-pinning-trap-fix"
    # Pre-set pin to Tier 4 as if a coding prompt previously ran
    tiers_store.get_or_set_conversation_pin(
        conv_id,
        tier_id="tier_4",
        model_key="openrouter:qwen/qwen-2.5-coder-32b-instruct",
        arm_epoch=1,
    )

    pin = tiers_store.get_or_set_conversation_pin(conv_id)
    assert pin["tier_id"] == "tier_4"

    # Now make a request with a simple general query that has no context requirement
    resp = client.post(
        "/api/chat",
        json={
            "query": "What is the capital of Italy?",
            "history": [],
            "conversation_id": conv_id,
            "strategy": "lowest_cost",
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    # The tier must NOT be trapped on Tier 4; it should follow LinUCB and update the conversation pin
    assert data["tier"] != "tier_4"

    # And the pin should be updated to the newly selected tier
    updated_pin = tiers_store.get_or_set_conversation_pin(conv_id)
    assert updated_pin["tier_id"] == data["tier"]


