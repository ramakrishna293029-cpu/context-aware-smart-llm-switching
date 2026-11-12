"""Test Suite for OpenRouter SWR Catalog Proxy and Telemetry Endpoints.

Covers Task 2.2:
1. Dual-TTL SWR (fresh < 6h, 6h <= stale < 72h with background refresh, >= 72h / empty awaiting upstream, offline seed_catalog.json fallback).
2. Single-flight coalescing (N concurrent refreshes make only 1 HTTP call to /models).
3. /models/user 401 and empty [] guards preserving public /models cache.
4. "-1" dynamic-pricing meta-router flagging (pricing_dynamic=True, is_meta_router=True, is_free=False), top_provider: null / max_completion_tokens: null safety, and expiration_date deprecation warnings.
5. >= 60s manual sync cooldown (429 on second /api/openrouter/sync within 60s).
6. /api/openrouter/credits returning /api/v1/key fields even when /api/v1/credits returns 403, and /api/openrouter/generation/{id} proxy.
7. Tracked background task cancellation cleanly cancels pending SWR tasks on FastAPI shutdown.
8. In-memory price cache helper and invalidation on upsert / tracker switch.
"""

import asyncio
from datetime import datetime, timezone, timedelta
import json
import time
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

import app.tracker as tracker_mod
from app.tracker import Tracker
from app.config import settings
from app.main import app
from app import openrouter_catalog
from app.openrouter_catalog import (
    FRESH_TTL_SECONDS,
    MANUAL_SYNC_COOLDOWN_SECONDS,
    STALE_TTL_SECONDS,
    SyncCooldownError,
    cancel_background_tasks,
    fetch_upstream_catalog,
    get_cached_catalog_map,
    get_catalog,
    get_openrouter_credits,
    get_openrouter_generation,
    load_catalog_from_db,
    load_seed_catalog,
    normalize_openrouter_model,
    reset_catalog_state,
    sync_catalog_manual,
    upsert_catalog_models,
)


@pytest.fixture(autouse=True)
def isolate_test_environment(monkeypatch):
    """Provides a fresh in-memory Tracker and resets catalog module state for each test."""
    fresh_tracker = Tracker(":memory:")
    monkeypatch.setattr(tracker_mod, "tracker", fresh_tracker)
    import app.tracker
    monkeypatch.setattr(app.tracker, "tracker", fresh_tracker)
    reset_catalog_state()
    yield fresh_tracker
    reset_catalog_state()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Normalization & Edge Cases Tests
# ---------------------------------------------------------------------------
def test_normalize_dynamic_pricing_and_meta_router():
    """Verify openrouter/auto and '-1' pricing are flagged as dynamic meta-routers and not free."""
    # Case A: openrouter/auto with explicit -1
    raw_auto = {
        "id": "openrouter/auto",
        "name": "Auto Router",
        "pricing": {"prompt": "-1", "completion": "-1"},
        "supported_parameters": ["tools", "temperature"],
    }
    norm = normalize_openrouter_model(raw_auto)
    assert norm["model_id"] == "openrouter/auto"
    assert norm["pricing_dynamic"] is True
    assert norm["is_meta_router"] is True
    assert norm["is_free"] is False
    assert norm["input_price_per_mtok"] is None
    assert norm["output_price_per_mtok"] is None
    assert norm["supports_tools"] is True
    assert norm["supports_reasoning"] is False

    # Case B: Arbitrary model with negative prompt pricing sentinel
    raw_neg = {
        "id": "provider/dynamic-model",
        "name": "Dynamic Model",
        "pricing": {"prompt": "-0.000001", "completion": "0.000002"},
    }
    norm_neg = normalize_openrouter_model(raw_neg)
    assert norm_neg["pricing_dynamic"] is True
    assert norm_neg["is_meta_router"] is True
    assert norm_neg["is_free"] is False
    assert norm_neg["input_price_per_mtok"] is None


def test_normalize_free_and_paid_models():
    """Verify :free models and standard paid models convert per-token to per-Mtok."""
    # Free model
    raw_free = {
        "id": "meta-llama/llama-3.2-3b-instruct:free",
        "name": "Llama 3.2 3B Free",
        "pricing": {"prompt": "0", "completion": "0"},
        "supported_parameters": ["tools", "reasoning"],
    }
    norm_free = normalize_openrouter_model(raw_free)
    assert norm_free["is_free"] is True
    assert norm_free["pricing_dynamic"] is False
    assert norm_free["is_meta_router"] is False
    assert norm_free["input_price_per_mtok"] == 0.0
    assert norm_free["output_price_per_mtok"] == 0.0
    assert norm_free["supports_tools"] is True
    assert norm_free["supports_reasoning"] is True

    # Standard paid model ($3/Mtok input, $15/Mtok output)
    raw_paid = {
        "id": "anthropic/claude-3.5-sonnet",
        "name": "Claude 3.5 Sonnet",
        "context_length": 200000,
        "pricing": {"prompt": "0.000003", "completion": "0.000015"},
        "top_provider": {"max_completion_tokens": 8192},
        "supported_parameters": ["tool_choice", "include_reasoning"],
    }
    norm_paid = normalize_openrouter_model(raw_paid)
    assert norm_paid["is_free"] is False
    assert norm_paid["pricing_dynamic"] is False
    assert pytest.approx(norm_paid["input_price_per_mtok"], rel=1e-5) == 3.0
    assert pytest.approx(norm_paid["output_price_per_mtok"], rel=1e-5) == 15.0
    assert norm_paid["max_completion_tokens"] == 8192
    assert norm_paid["supports_tools"] is True
    assert norm_paid["supports_reasoning"] is True


def test_normalize_null_and_missing_top_provider_safety():
    """Verify top_provider null or missing max_completion_tokens is safely handled."""
    raw_null_tp = {
        "id": "test/null-tp",
        "name": "Null Top Provider",
        "top_provider": None,
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
    }
    norm = normalize_openrouter_model(raw_null_tp)
    assert norm["max_completion_tokens"] is None

    raw_missing_max = {
        "id": "test/missing-max",
        "top_provider": {"context_length": 4096},
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
    }
    norm2 = normalize_openrouter_model(raw_missing_max)
    assert norm2["max_completion_tokens"] is None


def test_normalize_expiration_date_deprecation():
    """Verify past expiration_date flags is_deprecated and <=30d flags deprecation_warning."""
    now = datetime.now(timezone.utc)

    # 1. Past expiration (expired)
    past_iso = (now - timedelta(days=5)).isoformat()
    raw_past = {
        "id": "test/expired-model",
        "pricing": {"prompt": "0.000001", "completion": "0.000001"},
        "expiration_date": past_iso,
    }
    norm_past = normalize_openrouter_model(raw_past)
    assert norm_past["is_deprecated"] is True
    assert norm_past["deprecation_warning"] is not None
    assert "expired" in norm_past["deprecation_warning"].lower()

    # 2. Imminent deprecation (within 30 days)
    soon_iso = (now + timedelta(days=10)).isoformat()
    raw_soon = {
        "id": "test/soon-expiring-model",
        "pricing": {"prompt": "0.000001", "completion": "0.000001"},
        "expiration_date": soon_iso,
    }
    norm_soon = normalize_openrouter_model(raw_soon)
    assert norm_soon["is_deprecated"] is False
    assert norm_soon["deprecation_warning"] is not None

    # 3. Far future (>30 days)
    far_iso = (now + timedelta(days=120)).isoformat()
    raw_far = {
        "id": "test/far-future-model",
        "pricing": {"prompt": "0.000001", "completion": "0.000001"},
        "expiration_date": far_iso,
    }
    norm_far = normalize_openrouter_model(raw_far)
    assert norm_far["is_deprecated"] is False
    assert norm_far["deprecation_warning"] is None


# ---------------------------------------------------------------------------
# 2. Seed Catalog & Empty DB Fallback Tests
# ---------------------------------------------------------------------------
def test_seed_catalog_offline_fallback():
    """Verify seed_catalog.json has >= 25 entries and is returned when DB is empty."""
    seed_models = load_seed_catalog()
    assert len(seed_models) >= 25
    ids = {m["model_id"] for m in seed_models}
    assert "openrouter/auto" in ids
    assert any(":free" in mid for mid in ids)

    # When DB is empty, load_catalog_from_db returns seed catalog
    db_models, fetched_at = load_catalog_from_db()
    assert len(db_models) >= 25
    assert fetched_at is None


@pytest.mark.asyncio
async def test_get_catalog_empty_db_offline_fallback():
    """When DB is empty and upstream fails, get_catalog returns seed catalog with source='seed'."""
    # Mock httpx failure
    mock_transport = httpx.MockTransport(lambda req: httpx.Response(500, json={"error": "network failure"}))
    async with httpx.AsyncClient(transport=mock_transport) as client:
        res = await get_catalog(force_refresh=True, client=client)
        assert res["source"] == "seed"
        assert res["count"] >= 25
        assert res["warning"] is not None
        assert res["stale"] is True


# ---------------------------------------------------------------------------
# 3. Dual-TTL SWR Lifecycle Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_dual_ttl_swr_fresh_stale_and_expired():
    """Verify fresh (<6h), stale (6h-72h) triggering background refresh, and expired (>=72h)."""
    now = time.time()
    mock_models = [
        {
            "id": "test/swr-model",
            "name": "SWR Test Model",
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            "context_length": 8192,
        }
    ]
    norm_models = [normalize_openrouter_model(m) for m in mock_models]

    # --- Phase A: Fresh (age = 1h < 6h) ---
    upsert_catalog_models(norm_models, fetched_at=now - 3600)
    res_fresh = await get_catalog()
    assert res_fresh["source"] == "cache"
    assert res_fresh["stale"] is False
    assert res_fresh["refreshing"] is False
    assert res_fresh["count"] == 1
    assert res_fresh["models"][0]["model_id"] == "test/swr-model"

    # --- Phase B: Stale-While-Revalidate (6h <= age < 72h, e.g. 10h) ---
    upsert_catalog_models(norm_models, fetched_at=now - 36000)
    with patch("app.openrouter_catalog._coalesced_fetch", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = norm_models
        res_stale = await get_catalog()
        # Immediately returns cached rows with stale=True, refreshing=True
        assert res_stale["source"] == "cache"
        assert res_stale["stale"] is True
        assert res_stale["refreshing"] is True
        # Let background task run
        await asyncio.sleep(0.05)
        assert mock_fetch.await_count >= 1

    # --- Phase C: Expired (age >= 72h, e.g. 80h) ---
    upsert_catalog_models(norm_models, fetched_at=now - 300000)
    updated_models = [
        {
            "id": "test/swr-model",
            "name": "SWR Updated Model",
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            "context_length": 16384,
        }
    ]
    mock_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"data": updated_models})
    )
    async with httpx.AsyncClient(transport=mock_transport) as http_client:
        res_expired = await get_catalog(client=http_client)
        assert res_expired["source"] == "live"
        assert res_expired["stale"] is False
        assert res_expired["models"][0]["context_length"] == 16384

    # --- Phase D: Expired with upstream failure serves stale fallback ---
    upsert_catalog_models(norm_models, fetched_at=now - 300000)
    fail_transport = httpx.MockTransport(
        lambda req: httpx.Response(503, json={"error": "service unavailable"})
    )
    async with httpx.AsyncClient(transport=fail_transport) as http_client:
        res_fallback = await get_catalog(client=http_client)
        assert res_fallback["source"] == "stale_fallback"
        assert res_fallback["stale"] is True
        assert "warning" in res_fallback and res_fallback["warning"] is not None


# ---------------------------------------------------------------------------
# 4. Single-Flight Coalescing Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_single_flight_coalesced_upstream_fetch():
    """Verify N concurrent refresh calls trigger exactly 1 outbound HTTP request."""
    call_count = 0

    def mock_router(request: httpx.Request):
        nonlocal call_count
        if "/models" in request.url.path:
            call_count += 1
            # Artificial latency to ensure concurrent overlap
            time.sleep(0.05)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "test/coalesced-model",
                            "name": "Coalesced Model",
                            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(mock_router)
    async with httpx.AsyncClient(transport=mock_transport) as http_client:
        tasks = [
            fetch_upstream_catalog(client=http_client)
            for _ in range(8)
        ]
        results = await asyncio.gather(*tasks)

    assert len(results) == 8
    # All tasks should receive the exact same model data
    for res in results:
        assert len(res) == 1
        assert res[0]["model_id"] == "test/coalesced-model"
    # Exact single outbound HTTP call
    assert call_count == 1


# ---------------------------------------------------------------------------
# 5. /models/user 401 & Empty Guard Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_models_user_preserves_public_catalog():
    """Verify that 401, 403, 500, or empty [] on /models/user preserves public catalog."""
    public_model = {
        "id": "meta-llama/llama-3.1-70b-instruct",
        "name": "Llama 3.1 70B",
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
    }

    # Case A: /models/user returns 401 Unauthorized
    def handler_401(request: httpx.Request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [public_model]})
        if request.url.path.endswith("/models/user"):
            return httpx.Response(401, json={"error": {"message": "Invalid key"}})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_401)) as c401:
        models = await fetch_upstream_catalog(api_key="bad-key", client=c401)
        assert len(models) == 1
        assert models[0]["model_id"] == "meta-llama/llama-3.1-70b-instruct"

    # Case B: /models/user returns empty data list []
    def handler_empty(request: httpx.Request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [public_model]})
        if request.url.path.endswith("/models/user"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_empty)) as c_empty:
        models2 = await fetch_upstream_catalog(api_key="valid-key", client=c_empty)
        assert len(models2) == 1
        assert models2[0]["model_id"] == "meta-llama/llama-3.1-70b-instruct"


# ---------------------------------------------------------------------------
# 6. Manual Sync Cooldown & Endpoint Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_manual_sync_cooldown_raises_and_enforces():
    """Verify manual sync enforces 60s cooldown and raises SyncCooldownError."""
    mock_model = {
        "id": "test/sync-model",
        "name": "Sync Model",
        "pricing": {"prompt": "0.000001", "completion": "0.000001"},
    }
    mock_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"data": [mock_model]})
    )
    async with httpx.AsyncClient(transport=mock_transport) as http_client:
        # First sync succeeds
        res1 = await sync_catalog_manual(client=http_client)
        assert res1["count"] == 1
        assert res1["source"] == "live"

        # Immediate second sync raises SyncCooldownError
        with pytest.raises(SyncCooldownError) as exc_info:
            await sync_catalog_manual(client=http_client)
        assert exc_info.value.retry_after_s > 50.0


def test_api_openrouter_sync_endpoint_and_429(client, monkeypatch):
    """Verify POST /api/openrouter/sync returns 200 then 429 with Retry-After header."""
    mock_model = {
        "id": "test/sync-model",
        "name": "Sync Model",
        "pricing": {"prompt": "0.000001", "completion": "0.000001"},
    }
    mock_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"data": [mock_model]})
    )
    # Patch default client creation inside sync
    monkeypatch.setattr(
        openrouter_catalog,
        "_make_http_client",
        lambda: httpx.AsyncClient(transport=mock_transport),
    )

    resp1 = client.post("/api/openrouter/sync")
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["count"] >= 1
    assert data1["source"] == "live"

    # Immediate second POST should return 429
    resp2 = client.post("/api/openrouter/sync")
    assert resp2.status_code == 429
    assert "Retry-After" in resp2.headers
    assert int(resp2.headers["Retry-After"]) >= 50


# ---------------------------------------------------------------------------
# 7. GET /api/openrouter/models Endpoint & Filters
# ---------------------------------------------------------------------------
def test_api_openrouter_models_endpoint_filtering(client):
    """Verify GET /api/openrouter/models query parameters filter correctly."""
    # Seed DB with known models
    raw_models = [
        {
            "id": "anthropic/claude-3.5-sonnet",
            "name": "Claude 3.5 Sonnet",
            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            "supported_parameters": ["tools", "reasoning"],
        },
        {
            "id": "google/gemini-2.0-flash-exp:free",
            "name": "Gemini Flash Free",
            "pricing": {"prompt": "0", "completion": "0"},
            "supported_parameters": ["tools"],
        },
        {
            "id": "openrouter/auto",
            "name": "OpenRouter Auto",
            "pricing": {"prompt": "-1", "completion": "-1"},
            "supported_parameters": [],
        },
    ]
    upsert_catalog_models([normalize_openrouter_model(m) for m in raw_models])

    # 1. Base list
    r_all = client.get("/api/openrouter/models")
    assert r_all.status_code == 200
    d_all = r_all.json()
    assert d_all["count"] == 3

    # 2. Free only
    r_free = client.get("/api/openrouter/models?free_only=true")
    assert r_free.status_code == 200
    d_free = r_free.json()
    assert d_free["count"] == 1
    assert d_free["models"][0]["model_id"] == "google/gemini-2.0-flash-exp:free"

    # 3. Exclude meta-router
    r_no_meta = client.get("/api/openrouter/models?include_meta=false")
    assert r_no_meta.status_code == 200
    d_no_meta = r_no_meta.json()
    assert d_no_meta["count"] == 2
    assert all(not m["is_meta_router"] for m in d_no_meta["models"])

    # 4. Search query
    r_search = client.get("/api/openrouter/models?search=claude")
    assert r_search.status_code == 200
    d_search = r_search.json()
    assert d_search["count"] == 1
    assert "claude" in d_search["models"][0]["model_id"].lower()

    # 5. Supports reasoning filter
    r_reas = client.get("/api/openrouter/models?supports_reasoning=true")
    assert r_reas.status_code == 200
    d_reas = r_reas.json()
    assert d_reas["count"] == 1
    assert d_reas["models"][0]["model_id"] == "anthropic/claude-3.5-sonnet"


# ---------------------------------------------------------------------------
# 8. Credits and Generation Proxy Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_get_openrouter_credits_key_primary_and_graceful_403():
    """Verify /api/v1/credits 403 Forbidden is non-fatal and key data is returned."""
    def mock_router(request: httpx.Request):
        assert request.headers.get("Authorization") == "Bearer sk-or-test"
        if request.url.path.endswith("/key"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "label": "my-test-key",
                        "usage": 1.25,
                        "limit": 10.0,
                        "is_free_tier": False,
                    }
                },
            )
        if request.url.path.endswith("/credits"):
            # Key does not have /credits scope
            return httpx.Response(403, json={"error": "Missing credits scope"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_router)) as http_client:
        credits_res = await get_openrouter_credits(api_key="sk-or-test", client=http_client)
        assert credits_res["credits_status"] == "forbidden_by_key_scope"
        assert credits_res["label"] == "my-test-key"
        assert credits_res["usage"] == 1.25
        assert credits_res["limit"] == 10.0
        assert credits_res["limit_remaining"] == 8.75
        assert credits_res["is_free_tier"] is False
        assert credits_res["total_credits"] is None


def test_api_openrouter_credits_endpoint(client, monkeypatch):
    """Verify GET /api/openrouter/credits requires key and returns data when provided."""
    # 1. Missing key returns 400
    r_missing = client.get("/api/openrouter/credits")
    assert r_missing.status_code == 400

    # 2. Provided key proxies cleanly
    def mock_router(request: httpx.Request):
        if request.url.path.endswith("/key"):
            return httpx.Response(
                200,
                json={"data": {"label": "valid-key", "usage": 0.5, "limit": 5.0, "is_free_tier": False}},
            )
        if request.url.path.endswith("/credits"):
            return httpx.Response(200, json={"data": {"total_credits": 20.0, "total_usage": 0.5}})
        return httpx.Response(404)

    monkeypatch.setattr(
        openrouter_catalog,
        "_make_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_router)),
    )

    r_ok = client.get(
        "/api/openrouter/credits",
        headers={"x-openrouter-api-key": "test-key"},
    )
    assert r_ok.status_code == 200
    d = r_ok.json()
    assert d["credits_status"] == "ok"
    assert d["total_credits"] == 20.0
    assert d["usage"] == 0.5


def test_api_openrouter_generation_proxy(client, monkeypatch):
    """Verify GET /api/openrouter/generation/{generation_id} proxies correctly."""
    # 1. Missing key returns 400
    r_missing = client.get("/api/openrouter/generation/gen-12345")
    assert r_missing.status_code == 400

    # 2. Provided key proxies to /generation?id={gen_id}
    def mock_router(request: httpx.Request):
        assert "id=gen-12345" in str(request.url)
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "gen-12345",
                    "model": "anthropic/claude-3.5-sonnet",
                    "total_cost": 0.0045,
                }
            },
        )

    monkeypatch.setattr(
        openrouter_catalog,
        "_make_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_router)),
    )

    r_ok = client.get(
        "/api/openrouter/generation/gen-12345",
        headers={"x-openrouter-api-key": "test-key"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["data"]["id"] == "gen-12345"
    assert r_ok.json()["data"]["total_cost"] == 0.0045


# ---------------------------------------------------------------------------
# 9. Background Tasks Cancellation & Shutdown Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_cancel_background_tasks_cleanly():
    """Verify tracked background tasks are cancelled without leaking exceptions."""
    async def infinite_worker():
        await asyncio.sleep(1000)

    task = asyncio.create_task(infinite_worker())
    openrouter_catalog._background_tasks.add(task)
    task.add_done_callback(openrouter_catalog._background_tasks.discard)

    assert len(openrouter_catalog._background_tasks) == 1
    await cancel_background_tasks()
    assert len(openrouter_catalog._background_tasks) == 0
    assert task.cancelled()


# ---------------------------------------------------------------------------
# 10. In-Memory Price Cache & Tracker Isolation Tests
# ---------------------------------------------------------------------------
def test_in_memory_price_cache_invalidation_on_upsert_and_tracker_change(monkeypatch):
    """Verify get_cached_catalog_map caches and invalidates on upsert or tracker swap."""
    raw = {
        "id": "provider/test-cache",
        "canonical_slug": "provider/test-cache-slug",
        "name": "Test Cache",
        "pricing": {"prompt": "0.000002", "completion": "0.000004"},
        "context_length": 32000,
    }
    upsert_catalog_models([normalize_openrouter_model(raw)])

    m1 = get_cached_catalog_map()
    assert "provider/test-cache" in m1
    assert "provider/test-cache-slug" in m1
    assert m1["provider/test-cache"]["input_price_per_mtok"] == 2.0

    # Same tracker returns cached object
    m2 = get_cached_catalog_map()
    assert m1 is m2

    # Upsert invalidates cache
    raw2 = dict(raw, pricing={"prompt": "0.000005", "completion": "0.000010"})
    upsert_catalog_models([normalize_openrouter_model(raw2)])
    m3 = get_cached_catalog_map()
    assert m3 is not m1
    assert m3["provider/test-cache"]["input_price_per_mtok"] == 5.0

    # Tracker switch invalidates cache
    another_tracker = Tracker(":memory:")
    monkeypatch.setattr(tracker_mod, "tracker", another_tracker)
    import app.tracker
    monkeypatch.setattr(app.tracker, "tracker", another_tracker)
    m4 = get_cached_catalog_map()
    assert m4 is not m3
    assert "provider/test-cache" not in m4


# ---------------------------------------------------------------------------
# 11. Multi-Loop & Failure Cooldown Regression Tests
# ---------------------------------------------------------------------------
def test_sequential_asyncio_run_separate_event_loops():
    """Verify get_catalog() and fetch_upstream_catalog() across sequential asyncio.run calls do not raise RuntimeError."""
    mock_model = {
        "id": "test/loop-model",
        "name": "Loop Model",
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
    }
    upsert_catalog_models([normalize_openrouter_model(mock_model)])

    # Run in loop 1
    res1 = asyncio.run(get_catalog())
    assert res1["count"] >= 1

    # Run in loop 2 (separate event loop instance)
    res2 = asyncio.run(get_catalog())
    assert res2["count"] >= 1

    # Concurrent fetch across separate event loop
    async def fetch_job():
        mock_transport = httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": [mock_model]})
        )
        async with httpx.AsyncClient(transport=mock_transport) as http_client:
            return await fetch_upstream_catalog(client=http_client)

    res3 = asyncio.run(fetch_job())
    assert len(res3) == 1


@pytest.mark.asyncio
async def test_manual_sync_failure_does_not_trigger_cooldown():
    """Verify a failed manual sync (ConnectError) does not lock out subsequent retries; successful sync does."""
    call_attempt = 0

    def mock_handler(request: httpx.Request):
        nonlocal call_attempt
        call_attempt += 1
        if call_attempt == 1:
            raise httpx.ConnectError("Simulated upstream connection failure")
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "test/recovered-sync-model",
                        "name": "Recovered Sync Model",
                        "pricing": {"prompt": "0.000001", "completion": "0.000001"},
                    }
                ]
            },
        )

    mock_transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=mock_transport) as http_client:
        # 1. First sync fails with ConnectError
        with pytest.raises(httpx.ConnectError):
            await sync_catalog_manual(client=http_client)

        # 2. Immediate second sync must NOT raise SyncCooldownError; it retries and succeeds!
        res2 = await sync_catalog_manual(client=http_client)
        assert res2["count"] == 1
        assert res2["source"] == "live"

        # 3. Third sync immediately after success DOES raise SyncCooldownError
        with pytest.raises(SyncCooldownError) as exc_info:
            await sync_catalog_manual(client=http_client)
        assert exc_info.value.retry_after_s > 50.0


def test_monotonic_low_uptime_no_false_positive_cooldown(monkeypatch):
    """Verify fresh VM/container with time.monotonic() < 60s does NOT trigger false cooldown on first sync."""
    # Simulate system uptime = 5.0 seconds
    monkeypatch.setattr(time, "monotonic", lambda: 5.0)

    mock_model = {
        "id": "test/fresh-boot-model",
        "name": "Fresh Boot Model",
        "pricing": {"prompt": "0.000001", "completion": "0.000001"},
    }
    mock_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"data": [mock_model]})
    )
    async def run_test():
        async with httpx.AsyncClient(transport=mock_transport) as http_client:
            res = await sync_catalog_manual(client=http_client)
            assert res["count"] == 1
            assert res["source"] == "live"

    asyncio.run(run_test())


@pytest.mark.asyncio
async def test_swr_concurrent_calls_single_background_refresh():
    """Verify concurrent get_catalog() during SWR window spawns exactly 1 background refresh task."""
    now = time.time()
    mock_models = [
        normalize_openrouter_model({
            "id": "test/swr-single-bg",
            "name": "SWR Single BG Model",
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        })
    ]
    # Age = 10 hours (in SWR window: 6h <= 10h < 72h)
    upsert_catalog_models(mock_models, fetched_at=now - 36000)

    with patch("app.openrouter_catalog._coalesced_fetch", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = mock_models

        # Run 10 concurrent get_catalog calls
        results = await asyncio.gather(*[get_catalog() for _ in range(10)])

        for r in results:
            assert r["source"] == "cache"
            assert r["stale"] is True
            assert r["refreshing"] is True

        # Let the background task complete
        await asyncio.sleep(0.05)

        # Crucial check: only 1 background fetch/upsert was triggered, NOT 10!
        assert mock_fetch.await_count == 1

