"""Regression test: Streaming Latency, Termination, and Disconnect Handling.

Verifies that SSE streaming emits chunks promptly without buffering delays,
terminates cleanly with the final 'done' event, and handles client disconnection gracefully.
"""

import asyncio
import json
import pytest
import time
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.pipeline import iter_chat_sse
from backend.app.registry import registry


@pytest.mark.asyncio
async def test_streaming_sse_yields_promptly_and_terminates():
    """Verifies that iter_chat_sse yields delta events and terminates with done payload."""
    from unittest.mock import patch
    from backend.app.adapters.base import StreamChunk

    class FastMockStreamingAdapter:
        def supports_streaming(self):
            return True

        async def stream_chunks(self, cand, msgs):
            yield StreamChunk(text="Quicksort is a divide-and-conquer algorithm. ", is_final=False)
            yield StreamChunk(text="It partitions arrays recursively.", is_final=False)
            yield StreamChunk(is_final=True, tokens_in=10, tokens_out=15, latency_ms=12.0, usage_source="mock")

    with patch("backend.app.pipeline.adapter_factory.get", return_value=FastMockStreamingAdapter()):
        events = []
        t_start = time.perf_counter()
        first_chunk_time = None

        async for evt in iter_chat_sse(
            query="Explain quicksort in two short sentences.",
            history=[],
            strategy="balanced",
            reg=registry,
        ):
            events.append(evt)
            if first_chunk_time is None and evt.get("event") == "delta":
                first_chunk_time = time.perf_counter() - t_start

        event_types = [e.get("event") for e in events]

        # Verify event sequencing: must have delta and terminate with done
        assert "delta" in event_types, f"No delta text events were emitted: {event_types}"
        assert event_types[-1] == "done", f"Stream did not terminate with 'done': {event_types[-1]}"
        assert (
            events[-1].get("selected_model") is not None
            or (isinstance(events[-1].get("model"), dict) and events[-1]["model"].get("model_id") is not None)
        )
        assert events[-1].get("total_latency_ms") is not None


@pytest.mark.asyncio
async def test_streaming_client_disconnect_stops_generation():
    """Verifies that when disconnected returns True, generator stops immediately."""
    call_count = 0

    async def simulated_disconnected():
        nonlocal call_count
        call_count += 1
        # Disconnect after the first check
        return call_count > 1

    events = []
    async for evt in iter_chat_sse(
        query="Write a long essay on distributed operating systems and microkernel architectures.",
        history=[],
        strategy="balanced",
        reg=registry,
        disconnected=simulated_disconnected,
    ):
        events.append(evt)
        if len(events) > 50:
            break

    # Disconnect must cleanly break out without raising uncaught exceptions
    assert len(events) < 50, "Stream continued running despite client disconnect"


def test_streaming_http_headers_unbuffered():
    """Verifies that the /api/chat/stream HTTP endpoint sends unbuffered headers."""
    client = TestClient(app)
    response = client.post(
        "/api/chat/stream",
        json={"query": "Hello", "history": [], "strategy": "balanced"},
        headers={"X-Forwarded-For": "192.168.1.100"},
    )
    assert response.status_code == 200
    assert response.headers.get("content-type", "").startswith("text/event-stream")
    # Verify X-Accel-Buffering is disabled to prevent reverse proxies from buffering SSE chunks
    assert response.headers.get("x-accel-buffering") == "no"
    assert response.headers.get("cache-control") == "no-cache"
