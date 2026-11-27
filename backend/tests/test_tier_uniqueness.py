"""Tests for strict multi-model tier uniqueness and benchmark context criteria auditing."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import capability_profiler, tiers_store
from backend.app.main import app

client = TestClient(app)


def test_suggest_tiers_never_emits_duplicate_endpoint_or_canonical_model():
    # Include aliased duplicates across providers/prefixes and fewer unique items than num_tiers
    models = [
        {"model_id": "gemini-tier_1", "provider": "gemini", "endpoint_model": "gemini-3.5-flash-lite", "quality": 0.80, "context_window": 1048576, "expected_latency_ms": 250},
        {"model_id": "openrouter:google/gemini-3.5-flash-lite", "provider": "openrouter", "endpoint_model": "google/gemini-3.5-flash-lite", "quality": 0.80, "context_window": 1048576, "expected_latency_ms": 300},
        {"model_id": "groq-tier_2", "provider": "groq", "endpoint_model": "openai/gpt-oss-20b", "quality": 0.84, "context_window": 131072, "expected_latency_ms": 200},
        {"model_id": "gemini-tier_3", "provider": "gemini", "endpoint_model": "gemini-3.6-flash", "quality": 0.88, "context_window": 1048576, "expected_latency_ms": 400},
    ]
    res = capability_profiler.suggest_tiers(models, num_tiers=6)
    tiers = res["tiers"]
    # Must NEVER pad duplicates! Only as many tiers as distinct underlying models
    endpoints = [(t["provider"], t["endpoint_model"]) for t in tiers]
    assert len(endpoints) == len(set(endpoints)), f"Duplicate models returned: {endpoints}"
    # Canonical check: gemini-3.5-flash-lite shouldn't appear twice even with openrouter prefix
    assert len(tiers) <= 3


def test_tiers_store_rejects_duplicate_model_assignment_unless_swap_requested():
    tiers = tiers_store.list_tiers(include_disabled=False)
    assert len(tiers) >= 2
    t1 = tiers[0]
    t2 = tiers[1]

    # Attempting to assign t1's exact model to t2 without swap must raise DuplicateTierModelError
    raised = False
    try:
        tiers_store.assign_model(
            tier_id=t2["tier_id"],
            provider=t1["provider"],
            endpoint_model=t1["endpoint_model"],
        )
    except tiers_store.DuplicateTierModelError:
        raised = True
    assert raised, "Expected DuplicateTierModelError when assigning same model to two active tiers"

    # API POST /api/tiers with duplicate model must return 409 Conflict
    dup_create = client.post(
        "/api/tiers",
        json={
            "provider": t1["provider"],
            "endpoint_model": t1["endpoint_model"],
            "display_label": "Duplicate Tier",
        },
    )
    assert dup_create.status_code == 409, dup_create.text

    # API PUT /api/tiers/{tier_id} with duplicate without allow_swap returns 409 Conflict
    dup_assign = client.put(
        f"/api/tiers/{t2['tier_id']}",
        json={
            "provider": t1["provider"],
            "endpoint_model": t1["endpoint_model"],
        },
    )
    assert dup_assign.status_code == 409, dup_assign.text

    # API PUT with allow_swap=True succeeds and swaps t1 <-> t2 atomically leaving 0 duplicates
    swap_res = client.put(
        f"/api/tiers/{t2['tier_id']}",
        json={
            "provider": t1["provider"],
            "endpoint_model": t1["endpoint_model"],
            "allow_swap": True,
        },
    )
    assert swap_res.status_code == 200, swap_res.text
    after = tiers_store.list_tiers(include_disabled=False)
    models_after = [(t["provider"], t["endpoint_model"]) for t in after]
    assert len(models_after) == len(set(models_after))

    # Restore original positions via swap
    client.put(
        f"/api/tiers/{t2['tier_id']}",
        json={
            "provider": t2["provider"],
            "endpoint_model": t2["endpoint_model"],
            "allow_swap": True,
        },
    )


def test_long_context_benchmark_criteria_evaluates_gpt_oss_120b_cliff():
    res = capability_profiler.evaluate_model_context_criteria(
        {
            "model_id": "groq-tier_5",
            "provider": "groq",
            "endpoint_model": "openai/gpt-oss-120b",
            "context_window": 131072,
            "quality": 0.96,
        }
    )
    assert res["needs_auto_switch_for_long_context"] is True
    assert res["benchmark_safe_context_window"] <= 32768
    assert res["advertised_context_window"] == 131072
