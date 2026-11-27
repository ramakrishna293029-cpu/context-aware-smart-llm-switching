"""Tests for bandwidth-aware routing, token estimation, TPM filtering, and oversized compression."""

import asyncio
import httpx
import numpy as np
import pytest

from backend.app.adapters.base import ContextLengthExceededError, LLMResult
from backend.app.adapters.gemini import _error_from_response as gemini_error_from_response
from backend.app.adapters.openai import _error_from_response as openai_error_from_response
from backend.app.context import compress_oversized_prompt, estimate_tokens
from backend.app.eligibility import EligibilityFilter, bandwidth_tracker
from backend.app.features import feature_extractor
from backend.app.pipeline import _prepare_bandwidth_and_eligibility, execute_with_fallback
from backend.app.registry import ModelSpec
from backend.app.schemas import ChatMessage, ChatRequest


def _make_model(
    model_id: str,
    provider: str = "gemini",
    context_window: int = 1048576,
    tpm_limit: int | None = None,
    max_input_tokens: int | None = None,
    tier: str = "tier_3",
) -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        name=model_id,
        provider=provider,
        endpoint_model=model_id,
        api_key="test-key",
        base_url="https://example.com",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.2,
        expected_latency_ms=200.0,
        quality=0.9,
        reasoning=0.9,
        coding=0.9,
        context_window=context_window,
        tier=tier,
        tpm_limit=tpm_limit,
        max_input_tokens=max_input_tokens,
    )


def test_chat_request_accepts_over_1m_chars():
    req = ChatRequest(query="a" * 1_200_000)
    assert len(req.query) == 1_200_000


def test_estimate_tokens_density_and_safety_margin():
    prose = "This is a simple English sentence about cloud architecture. " * 20
    code = "def fn(x: dict[str, list[int]]) -> bool:\n    return bool(x.get('k', []))\n" * 20
    assert estimate_tokens(code) > estimate_tokens(prose) * (len(code) / len(prose) * 0.9)
    assert estimate_tokens(prose, safety_margin=True) >= estimate_tokens(prose, safety_margin=False)


def test_eligibility_excludes_low_tpm_and_live_capped_models():
    bandwidth_tracker.clear()
    groq_m = _make_model("groq-tier_2", provider="groq", context_window=131072, tpm_limit=8000, tier="tier_2")
    gemini_m = _make_model("gemini-tier_6", provider="gemini", context_window=1048576, tier="tier_6")
    ef = EligibilityFilter()

    res = ef.filter([groq_m, gemini_m], estimated_input_tokens=15000, estimated_output_tokens=512)
    assert [m.model_id for m in res.eligible_models] == ["gemini-tier_6"]
    assert "groq-tier_2" in res.ineligible_models
    assert "8000" in res.ineligible_models["groq-tier_2"]

    # Live headroom cap also filters a model dynamically
    bandwidth_tracker.record_cap("gemini-tier_6", 10000, ttl_s=30.0)
    res2 = ef.filter([groq_m, gemini_m], estimated_input_tokens=15000, estimated_output_tokens=512)
    assert res2.eligible_count == 0
    bandwidth_tracker.clear()


def test_oversized_prompt_auto_compresses_to_fit_largest_model():
    bandwidth_tracker.clear()
    small_m = _make_model("small-16k", context_window=16384, tier="tier_2")
    large_m = _make_model("large-32k", context_window=32768, tier="tier_6")

    # ~60k+ tokens of repeated paragraphs
    para = "System telemetry shows latency spikes in payment gateway node 7 during peak traffic.\n\n"
    huge_query = "Summarize the root cause:\n\n" + (para * 2500) + "\n\nProvide 3 bullet points."

    eff_q, in_tok, out_tok, elig, compressed, ratio = _prepare_bandwidth_and_eligibility(
        query=huge_query,
        history=[],
        candidate_models=[small_m, large_m],
    )
    assert compressed is True
    assert ratio is not None and ratio < 1.0
    assert elig.eligible_count >= 1
    assert any(m.model_id == "large-32k" for m in elig.eligible_models)
    assert estimate_tokens(eff_q, safety_margin=True) <= large_m.context_window


def test_adapter_error_taxonomy_maps_413_and_context_400():
    model = _make_model("groq-tier_4", provider="groq")
    req = httpx.Request("POST", "https://example.com")
    resp_413 = httpx.Response(413, text="Payload Too Large", request=req)
    resp_400 = httpx.Response(400, json={"error": {"message": "context_length_exceeded: max 8192"}}, request=req)
    resp_gem = httpx.Response(400, json={"error": {"message": "The input token count exceeds the maximum number of tokens"}}, request=req)

    assert isinstance(openai_error_from_response(model, resp_413), ContextLengthExceededError)
    assert isinstance(openai_error_from_response(model, resp_400), ContextLengthExceededError)
    assert isinstance(gemini_error_from_response(model, resp_gem), ContextLengthExceededError)


def test_execute_with_fallback_handles_context_length_error(monkeypatch):
    bandwidth_tracker.clear()
    m1 = _make_model("groq-tier_4", provider="groq", context_window=131072, tier="tier_4")
    m2 = _make_model("gemini-tier_6", provider="gemini", context_window=1048576, tier="tier_6")

    class FakeAdapter:
        async def generate(self, model, messages, **kwargs):
            if model.model_id == "groq-tier_4":
                raise ContextLengthExceededError("HTTP 413 - Request too large", status_code=413)
            return LLMResult(content="ok", text="ok", input_tokens=100, output_tokens=10)

    from backend.app.adapters import base as adapter_base
    monkeypatch.setattr(adapter_base.adapter_factory, "get", lambda provider: FakeAdapter())

    msgs = [ChatMessage(role="user", content="hello " * 2000)]
    res = asyncio.run(execute_with_fallback(msgs, [m1, m2]))
    assert res.served.model_id == "gemini-tier_6"
    assert res.fallback_used is True
    assert bandwidth_tracker.get_cap("groq-tier_4") is not None
    bandwidth_tracker.clear()


def test_feature_extractor_handles_huge_prompt():
    huge = ("def compute_routing_score(x):\n    return sum(x)\n" * 2000)
    vec = feature_extractor.extract(huge)
    assert vec.shape == (16,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)
