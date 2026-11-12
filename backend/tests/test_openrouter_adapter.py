"""Tests for OpenRouter Streaming Billing, Error Handling, and Analyzer Cost Parity.

Covers:
1. stream_chunks() billing capture (cost_usd, generation_id), omitting stream_options for OpenRouter,
   and stream_with_fallback() propagation onto LLMResult.
2. compute_cost() exact $0.00 (:free) safety and cost_usd precedence.
3. Mid-stream SSE error objects raising typed LLMAdapterErrors without swallowing.
4. HTTP 402, 429, 502, 503 typed mapping with Retry-After header parsing (numeric & HTTP-date).
5. analyzer_cost parity between run_unary_chat and iter_chat_sse.
"""

import asyncio
from datetime import datetime, timedelta, timezone
import email.utils
import json
from typing import AsyncIterator
import pytest
import httpx

from app.adapters.base import (
    InvalidApiKeyError,
    InvalidResponseError,
    LLMAdapterError,
    LLMResult,
    ModelUnavailableError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    StreamChunk,
)
from app.adapters.openai import OpenAICompatibleAdapter, _payload, _parse_retry_after
from app.analyzer_llm import AnalyzerDecision
from app.pipeline import (
    _compute_analyzer_cost,
    compute_cost,
    iter_chat_sse,
    run_unary_chat,
    stream_with_fallback,
)
from app.registry import ModelSpec
from app.schemas import ChatMessage


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

def _make_model(
    model_id: str = "openrouter/free-model",
    provider: str = "openrouter",
    base_url: str = "https://openrouter.ai/api/v1",
    input_price: float = 0.0,
    output_price: float = 0.0,
) -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        name="Test Model",
        tier="tier_1",
        provider=provider,
        endpoint_model="test/model",
        base_url=base_url,
        api_key="sk-test-key",
        input_price_per_mtok=input_price,
        output_price_per_mtok=output_price,
        expected_latency_ms=100.0,
        quality=0.8,
        reasoning=0.8,
        coding=0.8,
        context_window=8192,
    )


# ---------------------------------------------------------------------------
# 1. Base Class DTOs & Exception Hierarchy
# ---------------------------------------------------------------------------

def test_llm_adapter_error_optional_status_and_retry():
    err = LLMAdapterError("Base failure")
    assert str(err) == "Base failure"
    assert err.status_code is None
    assert err.retry_after_s is None

    err2 = RateLimitError("Rate limited", status_code=429, retry_after_s=5.5)
    assert str(err2) == "Rate limited"
    assert err2.status_code == 429
    assert err2.retry_after_s == 5.5


def test_llm_result_and_stream_chunk_fields():
    res = LLMResult(content="hi", cost_usd=0.0, generation_id="gen-abc")
    assert res.cost_usd == 0.0
    assert res.generation_id == "gen-abc"

    chunk = StreamChunk(text="delta", cost_usd=0.0012, generation_id="gen-chunk")
    assert chunk.cost_usd == 0.0012
    assert chunk.generation_id == "gen-chunk"


# ---------------------------------------------------------------------------
# 2. OpenRouter Payload & stream_options Omission
# ---------------------------------------------------------------------------

def test_payload_omits_stream_options_for_openrouter():
    messages = [ChatMessage(role="user", content="Hello")]

    # OpenRouter provider
    model_or = _make_model(provider="openrouter", base_url="https://openrouter.ai/api/v1")
    p_or = _payload(model_or, messages, stream=True)
    assert p_or["stream"] is True
    assert "stream_options" not in p_or

    # Base URL containing openrouter
    model_or_url = _make_model(provider="custom", base_url="https://openrouter.ai/api/v1")
    p_or_url = _payload(model_or_url, messages, stream=True)
    assert "stream_options" not in p_or_url

    # Non-OpenRouter streaming provider includes stream_options
    model_openai = _make_model(provider="openai", base_url="https://api.openai.com/v1")
    p_oa = _payload(model_openai, messages, stream=True)
    assert p_oa["stream"] is True
    assert p_oa.get("stream_options") == {"include_usage": True}


# ---------------------------------------------------------------------------
# 3. Stream Billing & Generation ID in stream_chunks() & stream_with_fallback()
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stream_chunks_captures_billing_and_generation_id_paid():
    captured_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(json.loads(request.content.decode()))
        sse_lines = [
            'data: {"id": "gen-paid-123", "choices": [{"delta": {"content": "Hello"}}]}\n\n',
            'data: {"id": "gen-paid-123", "choices": [{"delta": {"content": " world"}}]}\n\n',
            'data: {"id": "gen-paid-123", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.00123}}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream", "x-generation-id": "gen-header-999"},
            text="".join(sse_lines),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(provider_name="openrouter", client=client)
    model = _make_model(provider="openrouter")

    chunks = []
    async for chunk in adapter.stream_chunks(model, [ChatMessage(role="user", content="Test")]):
        chunks.append(chunk)

    # Verify stream_options was not sent
    assert len(captured_requests) == 1
    assert "stream_options" not in captured_requests[0]

    # Verify final chunk billing
    final_chunk = [c for c in chunks if c.is_final][0]
    assert final_chunk.tokens_in == 10
    assert final_chunk.tokens_out == 5
    assert final_chunk.cost_usd == 0.00123
    assert final_chunk.generation_id == "gen-paid-123"

    # Verify last_result
    last = adapter.last_result()
    assert last is not None
    assert last.cost_usd == 0.00123
    assert last.generation_id == "gen-paid-123"
    assert last.usage_source == "provider"


@pytest.mark.asyncio
async def test_stream_chunks_captures_billing_exact_zero_free():
    def handler(request: httpx.Request) -> httpx.Response:
        sse_lines = [
            'data: {"id": "gen-free-000", "choices": [{"delta": {"content": "Free answer"}}]}\n\n',
            'data: {"id": "gen-free-000", "choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 4, "cost": 0.0}}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text="".join(sse_lines))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(provider_name="openrouter", client=client)
    model = _make_model(provider="openrouter")

    chunks = []
    async for chunk in adapter.stream_chunks(model, [ChatMessage(role="user", content="Hi")]):
        chunks.append(chunk)

    final_chunk = [c for c in chunks if c.is_final][0]
    assert final_chunk.cost_usd is not None
    assert final_chunk.cost_usd == 0.0  # Not None, exact 0.0
    assert final_chunk.generation_id == "gen-free-000"

    last = adapter.last_result()
    assert last is not None
    assert last.cost_usd is not None
    assert last.cost_usd == 0.0
    assert last.generation_id == "gen-free-000"


@pytest.mark.asyncio
async def test_stream_with_fallback_propagates_cost_and_generation_id():
    class MockAdapter:
        def supports_streaming(self):
            return True

        async def stream_chunks(self, cand, messages):
            yield StreamChunk(text="Answer")
            yield StreamChunk(
                is_final=True,
                tokens_in=12,
                tokens_out=6,
                latency_ms=45.0,
                cost_usd=0.00042,
                generation_id="gen-stream-fb-1",
                usage_source="provider",
            )

    model = _make_model()
    messages = [ChatMessage(role="user", content="Test")]

    with pytest.MonkeyPatch.context() as mp:
        from app.adapters.factory import adapter_factory
        mp.setattr(adapter_factory, "get", lambda p: MockAdapter())

        results = []
        async for kind, payload in stream_with_fallback(messages, [model]):
            if kind == "complete":
                results.append(payload)

        assert len(results) == 1
        served, res, fallback_used, fallback_reason = results[0]
        assert served == model
        assert res.cost_usd == 0.00042
        assert res.generation_id == "gen-stream-fb-1"


# ---------------------------------------------------------------------------
# 4. compute_cost() Exact $0.00 (:free) Safety & Behavior
# ---------------------------------------------------------------------------

def test_compute_cost_exact_zero_and_cost_usd_precedence():
    model = _make_model(input_price=2.0, output_price=5.0)

    # 1. When result.cost_usd is 0.0, return 0.0 immediately even if model has pricing
    res_free = LLMResult(content="abc", input_tokens=100, output_tokens=50, cost_usd=0.0)
    assert compute_cost(model, res_free) == 0.0

    # 2. When result.cost_usd is positive, return it directly
    res_paid = LLMResult(content="abc", input_tokens=100, output_tokens=50, cost_usd=0.00789)
    assert compute_cost(model, res_paid) == 0.00789

    # 3. When result is None -> None
    assert compute_cost(model, None) is None

    # 4. When usage_source is "cache" -> None
    res_cache = LLMResult(content="cached", cost_usd=0.01, usage_source="cache")
    assert compute_cost(model, res_cache) is None

    # 5. When cost_usd is None, fall back to token estimation
    res_estimate = LLMResult(content="tokens", input_tokens=1000, output_tokens=2000, cost_usd=None, usage_source="provider")
    expected_est = (1000 * 2.0 + 2000 * 5.0) / 1_000_000
    assert compute_cost(model, res_estimate) == pytest.approx(expected_est)

    # 6. When cost_usd is None and usage_source is unavailable -> None
    res_unavail = LLMResult(content="fail", input_tokens=None, output_tokens=None, usage_source="unavailable")
    assert compute_cost(model, res_unavail) is None


# ---------------------------------------------------------------------------
# 5. Mid-stream SSE Error Detection & Typed Exceptions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stream_chunks_midstream_429_error_raises_directly():
    def handler(request: httpx.Request) -> httpx.Response:
        sse_lines = [
            'data: {"id": "gen-err-429", "choices": [{"delta": {"content": "Partial content"}}]}\n\n',
            'data: {"error": {"code": 429, "message": "Rate limit exceeded. Slow down."}}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text="".join(sse_lines))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(provider_name="openrouter", client=client)
    model = _make_model()

    chunks_received = []
    with pytest.raises(RateLimitError) as exc_info:
        async for chunk in adapter.stream_chunks(model, [ChatMessage(role="user", content="Hi")]):
            chunks_received.append(chunk)

    # Partial chunk was yielded before error
    assert any(c.text == "Partial content" for c in chunks_received)
    # Typed error has correct status code
    assert exc_info.value.status_code == 429
    assert "Rate limit exceeded" in str(exc_info.value)


@pytest.mark.asyncio
async def test_stream_chunks_midstream_502_error_raises_directly():
    def handler(request: httpx.Request) -> httpx.Response:
        sse_lines = [
            'data: {"id": "gen-err-502", "choices": [{"delta": {"content": "Starting response"}}]}\n\n',
            'data: {"error": {"code": 502, "message": "Upstream provider bad gateway"}}\n\n',
        ]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text="".join(sse_lines))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(provider_name="openrouter", client=client)
    model = _make_model()

    with pytest.raises(ProviderUnavailableError) as exc_info:
        async for _ in adapter.stream_chunks(model, [ChatMessage(role="user", content="Hi")]):
            pass

    assert exc_info.value.status_code == 502
    assert "Upstream provider bad gateway" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 6. HTTP Status Code Mapping & Retry-After Parsing
# ---------------------------------------------------------------------------

def test_parse_retry_after_numeric_and_http_date():
    # Numeric seconds
    resp_numeric = httpx.Response(429, headers={"Retry-After": "15.5"})
    assert _parse_retry_after(resp_numeric) == 15.5

    # Integer seconds
    resp_int = httpx.Response(429, headers={"retry-after": "60"})
    assert _parse_retry_after(resp_int) == 60.0

    # Negative seconds -> 0.0
    resp_neg = httpx.Response(429, headers={"Retry-After": "-5"})
    assert _parse_retry_after(resp_neg) == 0.0

    # HTTP-date in future
    future_time = datetime.now(timezone.utc) + timedelta(seconds=120)
    date_str = email.utils.format_datetime(future_time)
    resp_date = httpx.Response(429, headers={"Retry-After": date_str})
    parsed = _parse_retry_after(resp_date)
    assert parsed is not None
    assert 115 <= parsed <= 125

    # Missing header -> None
    resp_none = httpx.Response(429, headers={})
    assert _parse_retry_after(resp_none) is None

    # Malformed header -> None
    resp_malformed = httpx.Response(429, headers={"Retry-After": "invalid-date-or-number"})
    assert _parse_retry_after(resp_malformed) is None


@pytest.mark.asyncio
async def test_http_status_code_mapping_and_retry_after_in_generate():
    test_cases = [
        (400, InvalidResponseError, None),
        (401, InvalidApiKeyError, None),
        (402, ProviderUnavailableError, None),
        (403, InvalidApiKeyError, None),
        (404, ModelUnavailableError, None),
        (408, ProviderTimeoutError, None),
        (429, RateLimitError, "7.5"),
        (500, ProviderUnavailableError, None),
        (502, ProviderUnavailableError, None),
        (503, ProviderUnavailableError, "20"),
        (504, ProviderTimeoutError, None),
    ]

    for status, expected_exc, retry_header in test_cases:
        headers = {"Retry-After": retry_header} if retry_header else {}

        def handler(request: httpx.Request, s=status, h=headers) -> httpx.Response:
            return httpx.Response(s, headers=h, json={"error": {"message": f"Error {s}"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        adapter = OpenAICompatibleAdapter(provider_name="openrouter", client=client)
        model = _make_model()

        with pytest.raises(expected_exc) as exc_info:
            await adapter.generate(model, [ChatMessage(role="user", content="Ping")])

        err = exc_info.value
        assert err.status_code == status
        if retry_header:
            assert err.retry_after_s == float(retry_header)


@pytest.mark.asyncio
async def test_generate_billing_and_generation_id_extraction():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"x-generation-id": "gen-hdr-123"},
            json={
                "id": "gen-body-456",
                "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0025},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(provider_name="openrouter", client=client)
    model = _make_model()

    res = await adapter.generate(model, [ChatMessage(role="user", content="Hi")])
    assert res.cost_usd == 0.0025
    assert res.generation_id == "gen-body-456"
    assert res.usage_source == "provider"


@pytest.mark.asyncio
async def test_generate_free_model_zero_cost():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "gen-free-789",
                "choices": [{"message": {"role": "assistant", "content": "Free answer"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter(provider_name="openrouter", client=client)
    model = _make_model()

    res = await adapter.generate(model, [ChatMessage(role="user", content="Hi")])
    assert res.cost_usd is not None
    assert res.cost_usd == 0.0
    assert res.generation_id == "gen-free-789"
    assert res.usage_source == "provider"


# ---------------------------------------------------------------------------
# 7. Analyzer Cost Parity
# ---------------------------------------------------------------------------

def test_compute_analyzer_cost_helper():
    model_paid = _make_model(input_price=1.0, output_price=2.0)
    model_free = _make_model(input_price=0.0, output_price=0.0)

    # 1. Switch mode -> 0.0
    d_switch = AnalyzerDecision(
        task_type="general",
        complexity="low",
        required_capability="tier_1",
        reason="test reason",
        analyzer_model=model_paid,
        analyzer_result=LLMResult(input_tokens=100, output_tokens=20),
        answer_mode="switch",
    )
    assert _compute_analyzer_cost(d_switch) == 0.0

    # 2. Self mode paid with cost_usd
    d_paid = AnalyzerDecision(
        task_type="general",
        complexity="low",
        required_capability="tier_1",
        reason="test reason",
        analyzer_model=model_paid,
        analyzer_result=LLMResult(input_tokens=100, output_tokens=20, cost_usd=0.0003),
        answer_mode="self",
    )
    assert _compute_analyzer_cost(d_paid) == 0.0003

    # 3. Self mode free with cost_usd=0.0 -> must be exact 0.0 (not fallback 0.000005)
    d_free = AnalyzerDecision(
        task_type="general",
        complexity="low",
        required_capability="tier_1",
        reason="test reason",
        analyzer_model=model_free,
        analyzer_result=LLMResult(input_tokens=100, output_tokens=20, cost_usd=0.0),
        answer_mode="self",
    )
    assert _compute_analyzer_cost(d_free) == 0.0

    # 4. Self mode where compute_cost is None -> falls back to 0.000005
    d_none = AnalyzerDecision(
        task_type="general",
        complexity="low",
        required_capability="tier_1",
        reason="test reason",
        analyzer_model=model_paid,
        analyzer_result=LLMResult(input_tokens=100, output_tokens=20, cost_usd=None, usage_source="unavailable"),
        answer_mode="self",
    )
    assert _compute_analyzer_cost(d_none) == 0.000005


@pytest.mark.asyncio
async def test_analyzer_cost_parity_unary_vs_sse(monkeypatch):
    """Verify run_unary_chat and iter_chat_sse produce identical analyzer_cost."""
    from app.main import clear_completion_cache
    from app.registry import registry

    clear_completion_cache()

    model_analyzer = _make_model(
        model_id="test/analyzer",
        provider="openrouter",
        input_price=1.0,
        output_price=2.0,
    )
    # Self decision with input tokens
    self_decision = AnalyzerDecision(
        task_type="general",
        complexity="low",
        required_capability="tier_1",
        reason="Direct answer test",
        analyzer_model=model_analyzer,
        analyzer_result=LLMResult(
            input_tokens=150,
            output_tokens=30,
            cost_usd=0.00021,
            latency_ms=12.0,
        ),
        answer_mode="self",
        answer="Direct answer",
    )

    monkeypatch.setattr("app.pipeline._get_local_decision", lambda *a, **kw: self_decision)

    # 1. Run unary chat
    unary_resp = await run_unary_chat("parity-test-query", [], "balanced", registry)
    unary_analyzer_cost = unary_resp.analyzer.cost_usd

    # 2. Run SSE chat
    clear_completion_cache()
    sse_events = []
    async for event in iter_chat_sse("parity-test-query", [], "balanced", registry):
        sse_events.append(event)

    analyzer_evt = [e for e in sse_events if e.get("event") == "analyzer"][0]
    done_evt = [e for e in sse_events if e.get("event") == "done"][0]

    assert unary_analyzer_cost == pytest.approx(0.00021)
    assert analyzer_evt["info"]["cost_usd"] == pytest.approx(unary_analyzer_cost)
    assert done_evt["analyzer_cost_usd"] == pytest.approx(unary_analyzer_cost)
