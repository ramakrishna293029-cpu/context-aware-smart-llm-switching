"""Tests for benchmark-aware long-context criteria, auto-switching, TPM calibration, and RAG fallback."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import Settings
from backend.app.eligibility import EligibilityFilter, bandwidth_tracker
from backend.app.main import app
from backend.app.registry import KNOWN_MODELS, ModelRegistry, ModelSpec, build_models_from_credentials
from backend.app.security import ResolvedCredentials

client = TestClient(app)


def _multi_provider_models() -> list[ModelSpec]:
    creds = ResolvedCredentials(
        gemini_api_key="test-gem",
        groq_api_key="test-groq",
        openrouter_api_key="",
        openai_api_key="",
        custom_base_url="",
        custom_api_key="",
        custom_model="",
        gemini_analyzer_api_key="test-gem",
        gemini_tier1_api_key="test-gem",
        groq_tier2_api_key="test-groq",
        gemini_tier3_api_key="test-gem",
        groq_tier4_api_key="test-groq",
        groq_tier5_api_key="test-groq",
        gemini_tier6_api_key="test-gem",
    )
    return [m for m in build_models_from_credentials(creds, include_db_tiers=False) if m.tier != "analyzer"]


def test_small_text_keeps_small_models_eligible_while_long_text_auto_switches_off_cliff_models():
    models = _multi_provider_models()
    filt = EligibilityFilter()

    # 1. Small prompt (e.g. 500 tokens): ALL 6 tiers remain comfortably eligible
    small_res = filt.filter(
        models,
        estimated_input_tokens=500,
        estimated_output_tokens=256,
        enforce_long_context_benchmark=True,
    )
    eligible_ids = {m.model_id for m in small_res.eligible_models}
    assert "groq-tier_2" in eligible_ids
    assert "groq-tier_4" in eligible_ids
    assert "groq-tier_5" in eligible_ids
    assert "gemini-tier_1" in eligible_ids

    # 2. Long prompt (40,000 tokens > GPT-OSS 120B 32K benchmark cliff & 20B/Qwen 16K cliff)
    long_res = filt.filter(
        models,
        estimated_input_tokens=40000,
        estimated_output_tokens=512,
        enforce_long_context_benchmark=True,
    )
    long_ids = {m.model_id for m in long_res.eligible_models}
    assert "groq-tier_2" not in long_ids
    assert "groq-tier_4" not in long_ids
    assert "groq-tier_5" not in long_ids
    assert "gemini-tier_3" in long_ids
    assert "gemini-tier_6" in long_ids
    assert any("benchmark" in r.lower() for r in long_res.ineligible_models.values())


def test_long_uploaded_document_routes_to_long_context_tier_and_short_text_keeps_small_tier():
    bandwidth_tracker.clear()
    short_preview = client.post(
        "/api/route/preview",
        json={"query": "Hi there!", "strategy": "balanced"},
    )
    assert short_preview.status_code == 200, short_preview.text
    short_tier = short_preview.json()["selected_model"]["tier"]
    assert short_tier in ("tier_1", "tier_2", "tier_3")

    # Upload a ~40K token document (~160KB of varied paragraphs)
    long_doc_text = (
        "Enterprise Distributed Systems Architecture Specification Section. "
        "Latency budgets, consistent hashing rings, quorum replication, and failover slos. \n\n"
    ) * 1100
    up = client.post(
        "/api/documents",
        files=[("files", ("architecture_spec.md", long_doc_text.encode("utf-8"), "text/markdown"))],
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["documents"][0]["doc_id"]

    try:
        long_preview = client.post(
            "/api/route/preview",
            json={
                "query": "Summarize the key SLO tradeoffs in the attached specification.",
                "strategy": "balanced",
                "document_ids": [doc_id],
            },
        )
        assert long_preview.status_code == 200, long_preview.text
        data = long_preview.json()
        assert data["estimated_tokens"]["input_tokens"] > 32000
        selected_id = data["selected_model"]["model_id"]
        assert "gpt-oss" not in data["selected_model"]["name"].lower() or data["estimated_tokens"]["input_tokens"] <= 32768
        assert selected_id
    finally:
        client.delete(f"/api/documents/{doc_id}")


def test_openai_adapter_reads_x_ratelimit_limit_tokens_into_bandwidth_tracker():
    from backend.app.adapters.openai import _record_rate_limit_headers

    bandwidth_tracker.clear()
    spec = ModelSpec(
        model_id="groq-tier_5",
        name="openai/gpt-oss-120b (Tier 5)",
        provider="groq",
        endpoint_model="openai/gpt-oss-120b",
        api_key="test-key",
        base_url="https://api.groq.com/openai/v1",
        input_price_per_mtok=0.15,
        output_price_per_mtok=0.60,
        expected_latency_ms=480,
        quality=0.96,
        reasoning=0.97,
        coding=0.92,
        context_window=131072,
        tier="tier_5",
    )
    _record_rate_limit_headers(
        spec,
        {
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "6200",
        },
    )
    assert bandwidth_tracker.get_org_tpm("groq-tier_5") == 8000

    filt = EligibilityFilter()
    res = filt.filter(
        [spec],
        estimated_input_tokens=9000,
        estimated_output_tokens=512,
        enforce_long_context_benchmark=True,
    )
    assert res.eligible_count == 0
    assert "groq-tier_5" in res.ineligible_models
    bandwidth_tracker.clear()


def test_openrouter_only_fallback_assigns_distinct_models_for_all_six_tiers():
    creds = ResolvedCredentials(
        openrouter_api_key="sk-or-test-key",
        gemini_api_key="",
        groq_api_key="",
        openai_api_key="",
        custom_base_url="",
        custom_api_key="",
        custom_model="",
    )
    models = build_models_from_credentials(creds, Settings(), include_db_tiers=False)
    resp_models = [m for m in models if m.tier != "analyzer"]
    assert len(resp_models) >= 6
    endpoints = [(m.provider, m.endpoint_model) for m in resp_models]
    assert len(endpoints) == len(set(endpoints)), f"Duplicate endpoint in OpenRouter tiers: {endpoints}"


def test_known_models_gemini_pricing_matches_verified_nov_2026_rates():
    # Gemini 3.1 Flash-Lite: $0.25 / $1.50
    assert KNOWN_MODELS["gemini:gemini-3.1-flash-lite"][3] == 0.25
    assert KNOWN_MODELS["gemini:gemini-3.1-flash-lite"][4] == 1.50
    # Gemini 2.5 Flash: $0.30 / $2.50
    assert KNOWN_MODELS["gemini:gemini-2.5-flash"][3] == 0.30
    assert KNOWN_MODELS["gemini:gemini-2.5-flash"][4] == 2.50
