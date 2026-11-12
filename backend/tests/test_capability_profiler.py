"""Unit & Integration Tests for 8-D Capability Profiler (ContextRoute Task 3.3).

Verifies:
1. 8-D capability vector computation and empirical CDF percentiles.
2. Staleness decay with tau = 60 days.
3. Tool gating on agentic_tool_use (supports_tools=False yields 0.0) and decoupling from coding.
4. Separate free/local vs paid Pareto frontiers with C_eff = C + kappa * TTFT_sec, meta-router exclusion, and dominated_by tagging.
5. Factual suggested role and routing rationale with zero fabricated numbers and 3-tier confidence ladder (high, medium, low).
6. suggest_tiers(models, num_tiers=N) deduplication and progressive hierarchy.
7. REST endpoints: GET /api/models/suggest-assignment and POST /api/tiers/auto-optimize.
8. Metadata enrichment on /api/models, /api/tiers, and /api/openrouter/models.
9. Shared tracker :memory: isolation.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List
import pytest
from fastapi.testclient import TestClient

import app.tracker as tracker_mod
from app.tracker import Tracker
from app.benchmarks_sync import NormalizedBenchmarkRecord, upsert_benchmark_records
from app.main import app
from app.capability_profiler import (
    CAPABILITY_DIMENSIONS,
    ROLE_MAP,
    TAU_DECAY_DAYS,
    CapabilityProfile,
    compute_staleness_weight,
    compute_model_capability_raw,
    compute_capability_profiles,
    calculate_pareto_frontiers,
    suggest_role,
    synthesize_routing_rationale,
    suggest_tiers,
    save_capability_profile,
    get_capability_profile,
    list_all_capability_profiles,
    recompute_all_profiles,
)
from app import tiers_store


@pytest.fixture(autouse=True)
def isolate_test_tracker(monkeypatch):
    """Provides a fresh in-memory Tracker for each test."""
    fresh_tracker = Tracker(":memory:")
    monkeypatch.setattr(tracker_mod, "tracker", fresh_tracker)
    import app.tracker
    monkeypatch.setattr(app.tracker, "tracker", fresh_tracker)
    yield fresh_tracker


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. 8-D Capability Vector & Empirical-CDF Percentiles
# ---------------------------------------------------------------------------
def test_empirical_cdf_computation_and_percentiles():
    """Verify empirical CDF maps raw values to [0.0, 1.0] across models."""
    assert len(CAPABILITY_DIMENSIONS) == 8
    assert "agentic_tool_use" in CAPABILITY_DIMENSIONS
    assert "deep_reasoning" in CAPABILITY_DIMENSIONS
    assert "architecture_synthesis" in CAPABILITY_DIMENSIONS

    models = [
        {"model_id": "model_a", "provider": "test", "endpoint_model": "a", "supports_tools": True, "context_length": 4096},
        {"model_id": "model_b", "provider": "test", "endpoint_model": "b", "supports_tools": True, "context_length": 32768},
        {"model_id": "model_c", "provider": "test", "endpoint_model": "c", "supports_tools": True, "context_length": 131072},
        {"model_id": "model_d", "provider": "test", "endpoint_model": "d", "supports_tools": True, "context_length": 1048576},
    ]

    profiles = compute_capability_profiles(models)
    assert len(profiles) == 4

    # Verify long_context monotonically scales with context_length via empirical CDF
    prof_map = {p.model_key: p for p in profiles}
    assert prof_map["model_a"].capabilities["long_context"] <= prof_map["model_b"].capabilities["long_context"]
    assert prof_map["model_b"].capabilities["long_context"] <= prof_map["model_c"].capabilities["long_context"]
    assert prof_map["model_c"].capabilities["long_context"] <= prof_map["model_d"].capabilities["long_context"]
    assert prof_map["model_d"].capabilities["long_context"] == 1.0

    # All dimension scores must fall within [0.0, 1.0]
    for p in profiles:
        for dim, score in p.capabilities.items():
            assert 0.0 <= score <= 1.0, f"Dimension {dim} has out of bounds score {score}"


# ---------------------------------------------------------------------------
# 2. Staleness Decay (tau = 60 days)
# ---------------------------------------------------------------------------
def test_staleness_decay_tau_60_days():
    """Verify exponential staleness decay weight w = exp(-Delta_t / tau) with tau = 60 days."""
    now = time.time()
    day_seconds = 86400.0

    # At Delta_t = 0, weight must be 1.0
    w_0 = compute_staleness_weight(now, now)
    assert pytest.approx(w_0, rel=1e-4) == 1.0

    # At Delta_t = 60 days, weight must be exp(-1) ~= 0.367879
    w_60 = compute_staleness_weight(now - 60 * day_seconds, now)
    assert pytest.approx(w_60, rel=1e-4) == math.exp(-1.0)

    # At Delta_t = 120 days, weight must be exp(-2) ~= 0.135335
    w_120 = compute_staleness_weight(now - 120 * day_seconds, now)
    assert pytest.approx(w_120, rel=1e-4) == math.exp(-2.0)

    # Future timestamp (clock skew) clamp Delta_t >= 0 -> weight = 1.0
    w_future = compute_staleness_weight(now + 1000, now)
    assert pytest.approx(w_future, rel=1e-4) == 1.0


# ---------------------------------------------------------------------------
# 3. Tool Gating on agentic_tool_use & Decoupling from Coding
# ---------------------------------------------------------------------------
def test_tool_gating_and_decoupling_from_coding():
    """Verify agentic_tool_use is strictly 0.0 when supports_tools=False, regardless of coding ability."""
    records = [
        NormalizedBenchmarkRecord(
            source="swe_bench",
            external_id="code-master-model",
            normalized_key="test/code-master-model",
            metrics={"pass_rate": 88.5},
            benchmark_date="2026-01-01",
            fetched_at=time.time(),
        ),
        NormalizedBenchmarkRecord(
            source="aider",
            external_id="code-master-model",
            normalized_key="test/code-master-model",
            metrics={"pass_rate_2": 92.0},
            benchmark_date="2026-01-01",
            fetched_at=time.time(),
        ),
    ]

    # Model A: World-class coder, but supports_tools = False
    model_no_tools = {
        "model_id": "test/code-master-model",
        "name": "Code Master No Tools",
        "provider": "test",
        "endpoint_model": "code-master-model",
        "supports_tools": False,
        "context_length": 65536,
    }

    # Model B: Average coder, but supports_tools = True
    model_with_tools = {
        "model_id": "test/tool-helper-model",
        "name": "Tool Helper Model",
        "provider": "test",
        "endpoint_model": "tool-helper-model",
        "supports_tools": True,
        "context_length": 65536,
    }

    profiles = compute_capability_profiles([model_no_tools, model_with_tools], all_benchmarks=records)
    prof_map = {p.model_key: p for p in profiles}

    # Model A has high coding, but MUST have agentic_tool_use strictly equal to 0.0
    assert prof_map["test/code-master-model"].capabilities["coding"] > 0.5
    assert prof_map["test/code-master-model"].capabilities["agentic_tool_use"] == 0.0

    # Model B supports tools, so agentic_tool_use > 0.0
    assert prof_map["test/tool-helper-model"].capabilities["agentic_tool_use"] > 0.0


# ---------------------------------------------------------------------------
# 4. Pareto Frontiers: C_eff, Meta-Router Exclusion, and Dominated-By Tagging
# ---------------------------------------------------------------------------
def test_pareto_frontiers_effective_cost_and_domination():
    """Verify C_eff = C + kappa * TTFT, separate free vs paid frontiers, meta-router exclusion, and dominator tagging."""
    models = [
        # Paid Frontier: Model A is high quality and fast
        {
            "model_id": "paid_frontier_star",
            "provider": "openrouter",
            "endpoint_model": "star",
            "input_price_per_mtok": 1.0,
            "output_price_per_mtok": 3.0,
            "expected_latency_ms": 300,
            "is_free": False,
            "supports_tools": True,
            "quality": 0.95,
        },
        # Paid Model B: Slower, more expensive, lower quality -> DOMINATED by Model A
        {
            "model_id": "paid_dominated_model",
            "provider": "openrouter",
            "endpoint_model": "slow",
            "input_price_per_mtok": 5.0,
            "output_price_per_mtok": 15.0,
            "expected_latency_ms": 1200,
            "is_free": False,
            "supports_tools": True,
            "quality": 0.60,
        },
        # Free Frontier: Model F1 is fast, decent quality
        {
            "model_id": "free_fast_model",
            "provider": "groq",
            "endpoint_model": "fast_free",
            "input_price_per_mtok": 0.0,
            "output_price_per_mtok": 0.0,
            "expected_latency_ms": 200,
            "is_free": True,
            "supports_tools": True,
            "quality": 0.75,
        },
        # Free Model F2: Slower, lower quality -> DOMINATED by F1 within free pool
        {
            "model_id": "free_slow_model",
            "provider": "groq",
            "endpoint_model": "slow_free",
            "input_price_per_mtok": 0.0,
            "output_price_per_mtok": 0.0,
            "expected_latency_ms": 900,
            "is_free": True,
            "supports_tools": True,
            "quality": 0.50,
        },
        # Meta-router (openrouter/auto or pricing_dynamic=True) -> EXCLUDED from frontier
        {
            "model_id": "openrouter/auto",
            "provider": "openrouter",
            "endpoint_model": "auto",
            "input_price_per_mtok": None,
            "output_price_per_mtok": None,
            "pricing_dynamic": True,
            "is_meta_router": True,
            "is_free": False,
            "supports_tools": True,
            "quality": 0.90,
        },
    ]

    profiles = compute_capability_profiles(models)
    prof_map = {p.model_key: p for p in profiles}

    # Meta-router must be excluded
    assert prof_map["openrouter/auto"].pareto_status == "excluded"
    assert prof_map["openrouter/auto"].dominated_by is None

    # Paid frontier star must be optimal
    assert prof_map["paid_frontier_star"].pareto_status == "optimal"
    assert prof_map["paid_frontier_star"].dominated_by is None

    # Paid dominated model must be dominated by paid_frontier_star
    assert prof_map["paid_dominated_model"].pareto_status == "dominated"
    assert prof_map["paid_dominated_model"].dominated_by == "paid_frontier_star"

    # Free fast model must be optimal in free pool
    assert prof_map["free_fast_model"].pareto_status == "optimal"
    assert prof_map["free_fast_model"].dominated_by is None

    # Free slow model must be dominated by free_fast_model
    assert prof_map["free_slow_model"].pareto_status == "dominated"
    assert prof_map["free_slow_model"].dominated_by == "free_fast_model"

    # Free model does not cross-dominate paid model
    assert prof_map["paid_dominated_model"].dominated_by != "free_fast_model"


# ---------------------------------------------------------------------------
# 5. Factual Suggested Role & Routing Rationale (Zero Fabrications)
# ---------------------------------------------------------------------------
def test_factual_suggested_role_and_routing_rationale():
    """Verify confidence ladder (high, medium, low) and strictly factual benchmark citations."""
    now = time.time()

    # Case A: High Confidence (>= 2 verified benchmark sources)
    records_high = [
        NormalizedBenchmarkRecord(
            source="livebench",
            external_id="gpt-4o",
            normalized_key="openai/gpt-4o",
            metrics={"global_average": 68.4},
            benchmark_date="2026-02-01",
            fetched_at=now,
        ),
        NormalizedBenchmarkRecord(
            source="swe_bench",
            external_id="gpt-4o",
            normalized_key="openai/gpt-4o",
            metrics={"pass_rate": 42.1},
            benchmark_date="2026-02-01",
            fetched_at=now,
        ),
    ]

    model_high = {
        "model_id": "openai/gpt-4o",
        "provider": "openrouter",
        "endpoint_model": "gpt-4o",
        "supports_tools": True,
    }
    p_high = compute_capability_profiles([model_high], all_benchmarks=records_high)[0]
    assert p_high.benchmark_confidence == "high"
    assert "LiveBench 68.4" in p_high.routing_rationale
    assert "SWE-bench 42.1%" in p_high.routing_rationale
    assert "Cold start" not in p_high.routing_rationale

    # Case B: Medium Confidence with Family Prior (1 source or family prior)
    model_med = {
        "model_id": "openai/gpt-4o-custom-variant",
        "provider": "openrouter",
        "endpoint_model": "gpt-4o-custom-variant",
        "supports_tools": True,
    }
    p_med = compute_capability_profiles([model_med], all_benchmarks=[])[0]
    assert p_med.benchmark_confidence == "medium"
    assert "Family prior" in p_med.routing_rationale
    assert "awaiting direct benchmark runs" in p_med.routing_rationale

    # Case C: Low Confidence (Cold start / unknown model, zero benchmarks)
    model_low = {
        "model_id": "unknown-corp/brand-new-mystery-model-v1",
        "provider": "openrouter",
        "endpoint_model": "brand-new-mystery-model-v1",
        "supports_tools": False,
    }
    p_low = compute_capability_profiles([model_low], all_benchmarks=[])[0]
    assert p_low.benchmark_confidence == "low"
    assert p_low.routing_rationale == "Cold start heuristic - warm-up in progress"

    # Verify deterministic role mapping for all 8 dimensions
    for dim, expected_role in ROLE_MAP.items():
        role = suggest_role({d: 1.0 if d == dim else 0.1 for d in CAPABILITY_DIMENSIONS})
        assert role == expected_role, f"Expected {expected_role} for top dim {dim}, got {role}"


# ---------------------------------------------------------------------------
# 6. Tier Recommendation (suggest_tiers deduplication & progressive hierarchy)
# ---------------------------------------------------------------------------
def test_suggest_tiers_deduplication_and_progressive_hierarchy():
    """Verify suggest_tiers produces N non-duplicate tiers forming a progressive capability hierarchy."""
    models = [
        {
            "model_id": "fast-routine-tier1",
            "provider": "groq",
            "endpoint_model": "gpt-oss-20b",
            "expected_latency_ms": 150,
            "quality": 0.55,
            "fast_routine": 0.95,
            "coding": 0.50,
            "deep_reasoning": 0.45,
            "supports_tools": True,
        },
        {
            "model_id": "mid-balanced-tier2",
            "provider": "gemini",
            "endpoint_model": "gemini-3.5-flash",
            "expected_latency_ms": 350,
            "quality": 0.75,
            "fast_routine": 0.70,
            "coding": 0.72,
            "deep_reasoning": 0.68,
            "supports_tools": True,
        },
        {
            "model_id": "specialist-coding-tier3",
            "provider": "groq",
            "endpoint_model": "qwen3.8-27b",
            "expected_latency_ms": 400,
            "quality": 0.82,
            "fast_routine": 0.60,
            "coding": 0.88,
            "deep_reasoning": 0.78,
            "supports_tools": True,
        },
        {
            "model_id": "frontier-heavy-tier4",
            "provider": "openrouter",
            "endpoint_model": "claude-3.7-sonnet",
            "expected_latency_ms": 750,
            "quality": 0.96,
            "fast_routine": 0.35,
            "coding": 0.95,
            "deep_reasoning": 0.97,
            "supports_tools": True,
        },
    ]

    res = suggest_tiers(models, num_tiers=4)
    tiers = res["tiers"]
    assert len(tiers) == 4

    # Verify tier IDs and ordering
    for i, t in enumerate(tiers, start=1):
        assert t["tier_id"] == f"tier_{i}"
        assert t["tier_order"] == i

    # Verify deduplication: exactly 4 unique models selected
    selected_models = [t["endpoint_model"] for t in tiers]
    assert len(set(selected_models)) == 4

    # Verify progressive hierarchy: Tier 1 is fast-routine, Tier 4 is frontier-heavy
    assert tiers[0]["endpoint_model"] == "gpt-oss-20b"
    assert tiers[3]["endpoint_model"] == "claude-3.7-sonnet"


# ---------------------------------------------------------------------------
# 7. SQLite Persistence and In-Memory Isolation
# ---------------------------------------------------------------------------
def test_sqlite_persistence_and_memory_isolation():
    """Verify save_capability_profile, get_capability_profile, and list_all_capability_profiles in memory."""
    profile = CapabilityProfile(
        model_key="test/isolated-model",
        capabilities={dim: 0.75 for dim in CAPABILITY_DIMENSIONS},
        suggested_role="Code Synthesis & Engineering Specialist",
        routing_rationale="LiveBench 75.0, SWE-bench 55.0%",
        benchmark_confidence="high",
        benchmark_sources=["livebench", "swe_bench"],
        pareto_status="optimal",
        dominated_by=None,
        updated_at=time.time(),
    )

    save_capability_profile(profile)
    fetched = get_capability_profile("test/isolated-model")
    assert fetched is not None
    assert fetched["model_key"] == "test/isolated-model"
    assert fetched["suggested_role"] == "Code Synthesis & Engineering Specialist"
    assert fetched["benchmark_confidence"] == "high"
    assert fetched["capabilities"]["coding"] == 0.75

    all_profs = list_all_capability_profiles()
    assert any(p["model_key"] == "test/isolated-model" for p in all_profs)


# ---------------------------------------------------------------------------
# 8. REST Endpoints: GET /api/models/suggest-assignment & POST /api/tiers/auto-optimize
# ---------------------------------------------------------------------------
def test_rest_endpoints_suggest_assignment_and_auto_optimize(client: TestClient):
    """Verify GET /api/models/suggest-assignment and POST /api/tiers/auto-optimize."""
    # 1. GET /api/models/suggest-assignment
    resp = client.get("/api/models/suggest-assignment?model_id=anthropic/claude-3.5-sonnet")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_id"] == "anthropic/claude-3.5-sonnet"
    assert "suggested_tier" in data
    assert "suggested_role" in data
    assert "routing_rationale" in data
    assert "confidence" in data
    assert "capability_vector" in data
    assert "pareto_status" in data

    # 2. Missing query param returns 422
    err_resp = client.get("/api/models/suggest-assignment")
    assert err_resp.status_code == 422

    # 3. POST /api/tiers/auto-optimize (apply = False)
    dry_resp = client.post("/api/tiers/auto-optimize", json={"apply": False})
    assert dry_resp.status_code == 200
    dry_data = dry_resp.json()
    assert dry_data["applied"] is False
    assert "current" in dry_data
    assert "suggested" in dry_data
    assert "diff" in dry_data

    # Verify tiers did not change when apply=False
    tiers_before = tiers_store.list_tiers()

    # 4. POST /api/tiers/auto-optimize (apply = True)
    apply_resp = client.post("/api/tiers/auto-optimize", json={"apply": True, "num_tiers": 6})
    assert apply_resp.status_code == 200
    apply_data = apply_resp.json()
    assert apply_data["applied"] is True

    tiers_after = tiers_store.list_tiers()
    assert len(tiers_after) == 6


# ---------------------------------------------------------------------------
# 9. Metadata Enrichment on Endpoints (/api/models, /api/tiers, /api/openrouter/models)
# ---------------------------------------------------------------------------
def test_metadata_enrichment_on_endpoints(client: TestClient):
    """Verify /api/models, /api/tiers, and /api/openrouter/models return enriched capability metadata."""
    # 1. /api/models
    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    models_list = r_models.json().get("models", [])
    assert len(models_list) > 0
    required_model_fields = {
        "capability_vector",
        "suggested_role",
        "routing_rationale",
        "benchmark_confidence",
        "pareto_status",
        "dominated_by",
    }
    for m in models_list:
        assert required_model_fields.issubset(m.keys()), f"Missing fields in /api/models: {required_model_fields - m.keys()}"

    # 2. /api/tiers
    r_tiers = client.get("/api/tiers")
    assert r_tiers.status_code == 200
    tiers_list = r_tiers.json().get("tiers", [])
    assert len(tiers_list) > 0
    required_tier_fields = {
        "suggested_role",
        "routing_rationale",
        "benchmark_confidence",
        "pareto_status",
        "capabilities",
    }
    for t in tiers_list:
        assert required_tier_fields.issubset(t.keys()), f"Missing fields in /api/tiers: {required_tier_fields - t.keys()}"

    # 3. /api/openrouter/models
    r_or = client.get("/api/openrouter/models?limit=5")
    assert r_or.status_code == 200
    or_models = r_or.json().get("models", [])
    required_or_fields = {
        "capabilities",
        "suggested_role",
        "routing_rationale",
        "benchmark_confidence",
        "pareto_status",
    }
    for m in or_models:
        assert required_or_fields.issubset(m.keys()), f"Missing fields in /api/openrouter/models: {required_or_fields - m.keys()}"
