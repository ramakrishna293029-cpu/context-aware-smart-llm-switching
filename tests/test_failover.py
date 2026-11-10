"""Regression test: Failover Chain Execution and Fallback Routing.

Simulates primary model failure/outage and verifies that the fallback chain executes,
gracefully serving the client with a successful response from a backup tier.
"""

from unittest.mock import AsyncMock, patch
import pytest

from backend.app.adapters.base import LLMAdapterError, LLMResult, StreamChunk
from backend.app.pipeline import stream_with_fallback
from backend.app.registry import registry
from backend.app.schemas import ChatMessage


@pytest.mark.asyncio
async def test_failover_primary_outage_switches_to_fallback():
    """Simulates primary candidate failing and verifies automatic transition to candidate 2."""
    models = registry.available()
    assert len(models) >= 2
    primary = models[0]
    fallback = models[1]

    messages = [ChatMessage(role="user", content="Hello test")]

    # Mock adapter factory to make primary fail and fallback succeed
    class MockFailingPrimaryAdapter:
        def supports_streaming(self):
            return True

        async def stream_chunks(self, cand, msgs):
            if cand.model_id == primary.model_id:
                raise LLMAdapterError("Simulated primary upstream HTTP 503 Service Unavailable")
            # Fallback succeeds
            yield StreamChunk(text="Fallback greeting response", is_final=False)
            yield StreamChunk(is_final=True, tokens_in=5, tokens_out=8, latency_ms=45.0, usage_source="real")

    with patch("backend.app.pipeline.adapter_factory.get", return_value=MockFailingPrimaryAdapter()):
        chunks = []
        exec_result = None

        async for kind, payload in stream_with_fallback(messages, [primary, fallback]):
            if kind == "chunk":
                chunks.append(payload)
            elif kind == "complete":
                exec_result = payload

        assert exec_result is not None, "stream_with_fallback did not complete successfully"
        served_model, result, fallback_used, fallback_reason = exec_result

        # Must serve from fallback model
        assert served_model.model_id == fallback.model_id
        assert fallback_used is True
        assert "503 Service Unavailable" in (fallback_reason or "")
        assert any("Fallback greeting response" in (c.text or "") for c in chunks)
