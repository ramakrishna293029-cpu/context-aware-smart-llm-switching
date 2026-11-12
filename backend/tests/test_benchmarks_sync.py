"""Test Suite for Multi-Source External Benchmark Fetcher.

Covers Task 3.2:
1. Artificial Analysis v2:
   - Skips cleanly when unkeyed (status="missing_api_key", 0 HTTP calls, 0 quota increments).
   - When keyed, parses v2 payloads (performance_v3 / performance dual-envelope).
   - Enforces 100 req/24h quota window in external_feed_quota.
   - Excludes HTTP 401/403 responses from quota consumption.
2. LiveBench:
   - Fetches constants.js directly without hitting api.github.com.
   - Extracts release date regex, parses table_<date>.csv with csv.DictReader and categories_<date>.json.
   - Normalizes model keys via model_matcher.
3. SWE-bench Verified:
   - Filters strictly for split == "verified" / verified is True and warning is None.
   - Resolves resolve_rate.
4. Aider Leaderboard:
   - Parses official polyglot YAML via pyyaml.
   - Aggregates multi-row benchmarks grouped by model (max(pass_rate_2)).
5. EvalPlus:
   - Parses HumanEval+ and MBPP+ pass rates.
6. LMArena (Chatbot Arena):
   - Correctly paginates with offset += 100 up to limit or termination.
7. Fault-isolation in sync_all_benchmarks:
   - Exception/failure in one source never fails or blocks other sources.
8. SQLite persistence:
   - upsert_benchmark_records, load_benchmarks_for_model, load_all_benchmark_records.
9. Manual sync cooldown:
   - Enforces >= 60.0s cooldown; POST /api/benchmarks/sync returns 429 with Retry-After.
10. Background task tracking and shutdown cancellation:
    - cancel_benchmark_tasks() cancels all active benchmark tasks gracefully.
"""

import asyncio
import dataclasses
from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

import app.tracker as tracker_mod
from app.tracker import Tracker
from app.config import settings
from app.main import app

# Import under test (benchmarks_sync)
import app.benchmarks_sync as benchmarks_sync
from app.benchmarks_sync import (
    AA_MAX_REQUESTS_PER_WINDOW,
    AA_WINDOW_SECONDS,
    FEED_FRESH_TTL_SECONDS,
    FEED_STALE_TTL_SECONDS,
    MANUAL_SYNC_COOLDOWN_SECONDS,
    NormalizedBenchmarkRecord,
    SyncCooldownError,
    cancel_benchmark_tasks,
    check_feed_quota,
    fetch_aider,
    fetch_artificial_analysis,
    fetch_eq_bench,
    fetch_evalplus,
    fetch_litellm,
    fetch_livebench,
    fetch_lmarena,
    fetch_swe_bench,
    get_feed_status,
    get_sources_summary,
    load_all_benchmark_records,
    load_benchmarks_for_model,
    record_feed_attempt,
    reset_benchmarks_state,
    sync_all_benchmarks,
    sync_all_benchmarks_manual,
    upsert_benchmark_records,
)


@pytest.fixture(autouse=True)
def isolate_test_environment(monkeypatch):
    """Provides an isolated in-memory Tracker and resets benchmarks module state."""
    fresh_tracker = Tracker(":memory:")
    monkeypatch.setattr(tracker_mod, "tracker", fresh_tracker)
    import app.tracker
    monkeypatch.setattr(app.tracker, "tracker", fresh_tracker)
    reset_benchmarks_state()
    yield fresh_tracker
    reset_benchmarks_state()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. Artificial Analysis v2 Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_aa_skips_when_unkeyed(monkeypatch):
    """When API key is empty/None, skip fetch cleanly with status='missing_api_key',

    0 HTTP calls, and 0 quota increments.
    """
    monkeypatch.setattr(
        benchmarks_sync,
        "settings",
        dataclasses.replace(settings, artificial_analysis_api_key=""),
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    records = await fetch_artificial_analysis(api_key=None, client=mock_client)

    assert records == []
    assert mock_client.get.call_count == 0
    status = get_feed_status("artificial_analysis")
    assert status.get("last_status") == "missing_api_key"
    assert status.get("request_count", 0) == 0


@pytest.mark.asyncio
async def test_aa_parses_v2_dual_envelope_performance_v3(monkeypatch):
    """Keyed AA fetch parses performance_v3 / performance envelopes and increments quota."""
    mock_payload = {
        "data": [
            {
                "id": "meta-llama/llama-3.1-70b-instruct",
                "name": "Llama 3.1 70B Instruct",
                "benchmark_date": "2024-11-01",
                "performance_v3": {
                    "coding": 82.5,
                    "math": 76.0,
                    "reasoning": 85.0,
                    "latency_ttft_ms": 250.0,
                    "throughput_tokens_per_second": 88.0,
                },
            },
            {
                "id": "anthropic/claude-3-5-sonnet",
                "name": "Claude 3.5 Sonnet",
                "benchmark_date": "2024-11-01",
                "performance": {
                    "coding": 93.7,
                    "math": 88.0,
                    "reasoning": 92.0,
                },
            },
        ]
    }

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_payload

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = mock_response

    records = await fetch_artificial_analysis(api_key="test-key-123", client=mock_client)

    assert len(records) == 2
    r0 = records[0]
    assert r0.source == "artificial_analysis"
    assert r0.external_id == "meta-llama/llama-3.1-70b-instruct"
    assert r0.normalized_key == "llama-3.1-70b-instruct"
    assert r0.metrics.get("coding") == 82.5
    assert r0.metrics.get("math") == 76.0
    assert r0.metrics.get("reasoning") == 85.0

    r1 = records[1]
    assert r1.source == "artificial_analysis"
    assert r1.external_id == "anthropic/claude-3-5-sonnet"
    assert r1.normalized_key == "claude-3.5-sonnet"
    assert r1.metrics.get("coding") == 93.7

    status = get_feed_status("artificial_analysis")
    assert status.get("last_status") == "ok"
    assert status.get("request_count") == 1


@pytest.mark.asyncio
async def test_aa_quota_limit_and_unauthorized_exclusion(monkeypatch):
    """Enforces 100 req/24h quota, skips when quota reached, and excludes 401/403 from quota count."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    # 1. 401 Unauthorized does NOT increment quota
    mock_401 = MagicMock(spec=httpx.Response)
    mock_401.status_code = 401
    mock_client.get.return_value = mock_401

    records = await fetch_artificial_analysis(api_key="bad-key", client=mock_client)
    assert records == []
    status = get_feed_status("artificial_analysis")
    assert status.get("last_status") == "unauthorized"
    assert status.get("request_count", 0) == 0

    # 2. Simulate reaching quota limit (100 requests in current window)
    tracker = tracker_mod.tracker
    with tracker._lock, tracker._connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO external_feed_quota (source, window_start, request_count, last_attempt_at, last_status) VALUES (?, ?, ?, ?, ?)",
            ("artificial_analysis", time.time(), AA_MAX_REQUESTS_PER_WINDOW, time.time(), "ok"),
        )

    # Verify check_feed_quota returns False
    assert check_feed_quota("artificial_analysis") is False

    # Calling fetch when quota exceeded must NOT make HTTP request
    mock_client.get.reset_mock()
    records2 = await fetch_artificial_analysis(api_key="valid-key", client=mock_client)
    assert records2 == []
    assert mock_client.get.call_count == 0
    status2 = get_feed_status("artificial_analysis")
    assert status2.get("last_status") == "quota_exceeded"


# ---------------------------------------------------------------------------
# 2. LiveBench Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_livebench_constants_and_csv_parsing():
    """LiveBench fetches constants.js without hitting api.github.com, parses CSV and categories JSON."""
    constants_js = """
    export const BENCHMARK_DATES = ["2024-06-24", "2024-11-25"];
    export const LATEST_RELEASE = "2024-11-25";
    """
    table_csv = (
        "Model,Average,Coding,Data Analysis,Language,IF,Math,Reasoning\n"
        "gpt-4o-2024-11-20,68.2,74.5,65.0,72.1,80.0,62.3,55.4\n"
        "claude-3-5-sonnet-20241022,71.0,79.2,68.4,75.0,83.1,64.2,56.0\n"
    )
    categories_json = {"Coding": 0.2, "Math": 0.2, "Reasoning": 0.2}

    async def mock_get(url, *args, **kwargs):
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 200
        url_str = str(url)
        if "constants.js" in url_str:
            resp.text = constants_js
        elif "table_" in url_str:
            resp.text = table_csv
        elif "categories_" in url_str:
            resp.json.return_value = categories_json
        else:
            resp.status_code = 404
        return resp

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.side_effect = mock_get

    records = await fetch_livebench(client=mock_client)

    assert len(records) == 2
    r_gpt = next(r for r in records if "gpt-4o" in r.external_id)
    assert r_gpt.source == "livebench"
    assert r_gpt.normalized_key == "gpt-4o"
    assert r_gpt.benchmark_date == "2024-11-25"
    assert r_gpt.metrics.get("coding") == 74.5
    assert r_gpt.metrics.get("average") == 68.2
    assert r_gpt.metrics.get("reasoning") == 55.4
    assert r_gpt.metrics.get("categories") == categories_json

    r_claude = next(r for r in records if "claude" in r.external_id)
    assert r_claude.source == "livebench"
    assert r_claude.normalized_key == "claude-3.5-sonnet"
    assert r_claude.metrics.get("coding") == 79.2
    assert r_claude.metrics.get("categories") == categories_json

    # Verify api.github.com was NEVER targeted
    for call in mock_client.get.call_args_list:
        called_url = str(call[0][0])
        assert "api.github.com" not in called_url


# ---------------------------------------------------------------------------
# 3. SWE-bench Verified Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_swe_bench_verified_filter():
    """SWE-bench filters strictly for verified is True / split == 'verified' and warning is None."""
    mock_payload = [
        {
            "model": "anthropic/claude-3-5-sonnet-20241022",
            "split": "verified",
            "verified": True,
            "warning": None,
            "resolved": 195,
            "total": 500,
            "resolve_rate": 39.0,
            "date": "2024-10-23",
        },
        {
            "model": "disqualified-model-run",
            "split": "verified",
            "verified": True,
            "warning": "Harness contamination disqualification",
            "resolve_rate": 45.0,
        },
        {
            "model": "unverified-lite-model",
            "split": "lite",
            "verified": False,
            "warning": None,
            "resolve_rate": 22.0,
        },
    ]

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_payload

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = mock_resp

    records = await fetch_swe_bench(client=mock_client)

    assert len(records) == 1
    r = records[0]
    assert r.source == "swe_bench"
    assert r.external_id == "anthropic/claude-3-5-sonnet-20241022"
    assert r.normalized_key == "claude-3.5-sonnet"
    assert r.metrics.get("resolve_rate") == 39.0
    assert r.metrics.get("resolved") == 195
    assert r.metrics.get("total") == 500


# ---------------------------------------------------------------------------
# 4. Aider Leaderboard Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_aider_yaml_multi_row_max_aggregation():
    """Aider parses YAML via yaml.safe_load and aggregates multi-row models with max(pass_rate_2)."""
    yaml_text = """
- model: claude-3-5-sonnet-20241022
  edit_format: diff
  pass_rate_2: 77.2
  date: "2024-10-24"
- model: claude-3-5-sonnet-20241022
  edit_format: whole
  pass_rate_2: 84.0
  date: "2024-10-25"
- model: gpt-4o-2024-08-06
  edit_format: diff
  pass_rate_2: 73.1
  date: "2024-08-10"
"""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.text = yaml_text

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = mock_resp

    records = await fetch_aider(client=mock_client)

    assert len(records) == 2
    r_claude = next(r for r in records if "claude" in r.external_id)
    assert r_claude.source == "aider"
    assert r_claude.normalized_key == "claude-3.5-sonnet"
    # Must aggregate to maximum pass_rate_2 (84.0, not 77.2)
    assert r_claude.metrics.get("pass_rate_2") == 84.0

    r_gpt = next(r for r in records if "gpt-4o" in r.external_id)
    assert r_gpt.source == "aider"
    assert r_gpt.normalized_key == "gpt-4o"
    assert r_gpt.metrics.get("pass_rate_2") == 73.1


# ---------------------------------------------------------------------------
# 5. EvalPlus Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_evalplus_humaneval_mbpp_pass_rates():
    """EvalPlus extracts humaneval+ and mbpp+ pass@1 scores."""
    mock_payload = {
        "results": {
            "deepseek-ai/deepseek-coder-33b-instruct": {
                "humaneval": {"pass@1": 79.3},
                "humaneval+": {"pass@1": 73.2},
                "mbpp": {"pass@1": 70.1},
                "mbpp+": {"pass@1": 62.4},
            },
            "meta-llama/llama-3.1-70b-instruct": {
                "humaneval": {"pass@1": 80.5},
                "humaneval+": {"pass@1": 75.0},
                "mbpp": {"pass@1": 74.0},
                "mbpp+": {"pass@1": 65.0},
            },
        }
    }

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_payload

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = mock_resp

    records = await fetch_evalplus(client=mock_client)

    assert len(records) == 2
    r_ds = next(r for r in records if "deepseek-coder" in r.external_id)
    assert r_ds.source == "evalplus"
    assert r_ds.normalized_key == "deepseek-coder-33b-instruct"
    assert r_ds.metrics.get("humaneval_plus") == 73.2
    assert r_ds.metrics.get("mbpp_plus") == 62.4


# ---------------------------------------------------------------------------
# 6. LMArena Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_lmarena_pagination():
    """LMArena paginates with offset += 100 until termination or cap."""
    page0 = [
        {"model": f"model-p0-{i}", "arena_elo": 1200 + i, "coding_elo": 1150 + i}
        for i in range(100)
    ]
    page1 = [
        {"model": f"model-p1-{i}", "arena_elo": 1100 + i, "coding_elo": 1050 + i}
        for i in range(50)
    ]

    async def mock_get(url, *args, **kwargs):
        params = kwargs.get("params", {})
        offset = params.get("offset", 0)
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 200
        if offset == 0:
            resp.json.return_value = page0
        elif offset == 100:
            resp.json.return_value = page1
        else:
            resp.json.return_value = []
        return resp

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.side_effect = mock_get

    records = await fetch_lmarena(client=mock_client)

    # 100 on page 0 + 50 on page 1 = 150 records
    assert len(records) == 150
    assert records[0].source == "lmarena"
    assert records[0].external_id == "model-p0-0"
    assert records[0].metrics.get("arena_elo") == 1200


# ---------------------------------------------------------------------------
# 7. Fault-Isolation in sync_all_benchmarks
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_sync_all_benchmarks_fault_isolation(monkeypatch):
    """Failure or 503 exception in one source does NOT fail or abort other sources."""
    # Mock individual fetchers: livebench raises exception, aider returns records
    async def failing_livebench(*args, **kwargs):
        raise httpx.ConnectError("Connection refused to github raw")

    async def working_aider(*args, **kwargs):
        return [
            NormalizedBenchmarkRecord(
                source="aider",
                external_id="claude-3-5-sonnet",
                normalized_key="claude-3.5-sonnet",
                metrics={"pass_rate_2": 84.0},
                benchmark_date="2024-11-01",
                fetched_at=time.time(),
            )
        ]

    monkeypatch.setattr(benchmarks_sync, "fetch_livebench", failing_livebench)
    monkeypatch.setattr(benchmarks_sync, "fetch_aider", working_aider)
    monkeypatch.setattr(benchmarks_sync, "fetch_artificial_analysis", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_swe_bench", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_evalplus", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_lmarena", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_eq_bench", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_litellm", AsyncMock(return_value=[]))

    summary = await sync_all_benchmarks(force_refresh=True)

    assert "sources" in summary
    assert summary["sources"]["aider"]["status"] == "ok"
    assert summary["sources"]["aider"]["count"] == 1
    assert summary["sources"]["livebench"]["status"] == "error"

    # Verify aider record was saved in DB despite livebench failure
    records = load_benchmarks_for_model("claude-3.5-sonnet")
    assert len(records) == 1
    assert records[0].source == "aider"


# ---------------------------------------------------------------------------
# 8. SQLite Persistence & Query Tests
# ---------------------------------------------------------------------------
def test_sqlite_upsert_and_query_by_model():
    """Verify upsert_benchmark_records and load_benchmarks_for_model work on active tracker."""
    records = [
        NormalizedBenchmarkRecord(
            source="aider",
            external_id="claude-3-5-sonnet-20241022",
            normalized_key="claude-3.5-sonnet",
            metrics={"pass_rate_2": 84.0},
            benchmark_date="2024-10-25",
            fetched_at=time.time(),
        ),
        NormalizedBenchmarkRecord(
            source="livebench",
            external_id="claude-3-5-sonnet-20241022",
            normalized_key="claude-3.5-sonnet",
            metrics={"average": 71.0, "coding": 79.2},
            benchmark_date="2024-11-25",
            fetched_at=time.time(),
        ),
        NormalizedBenchmarkRecord(
            source="aider",
            external_id="gpt-4o",
            normalized_key="gpt-4o",
            metrics={"pass_rate_2": 73.1},
            benchmark_date="2024-08-10",
            fetched_at=time.time(),
        ),
    ]

    count = upsert_benchmark_records(records)
    assert count == 3

    # Query for claude-3.5-sonnet
    claude_records = load_benchmarks_for_model("claude-3.5-sonnet")
    assert len(claude_records) == 2
    sources = {r.source for r in claude_records}
    assert sources == {"aider", "livebench"}

    # Query all
    all_records = load_all_benchmark_records()
    assert len(all_records) == 3

    # Idempotent re-upsert (update payload)
    updated_record = NormalizedBenchmarkRecord(
        source="aider",
        external_id="claude-3-5-sonnet-20241022",
        normalized_key="claude-3.5-sonnet",
        metrics={"pass_rate_2": 88.5},  # updated score
        benchmark_date="2024-11-01",
        fetched_at=time.time(),
    )
    upsert_benchmark_records([updated_record])
    all_records_after = load_all_benchmark_records()
    assert len(all_records_after) == 3  # Count unchanged due to UNIQUE(source, external_id)
    claude_aider = next(r for r in load_benchmarks_for_model("claude-3.5-sonnet") if r.source == "aider")
    assert claude_aider.metrics.get("pass_rate_2") == 88.5


# ---------------------------------------------------------------------------
# 9. Manual Sync Cooldown & REST Endpoints
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_manual_sync_cooldown_and_429_endpoint(client, monkeypatch):
    """Enforces 60s manual sync cooldown and returns 429 with Retry-After header."""
    # Stub sync_all_benchmarks so we don't trigger outbound networks
    monkeypatch.setattr(
        benchmarks_sync,
        "sync_all_benchmarks",
        AsyncMock(return_value={"status": "ok", "total_upserted": 5}),
    )

    # First manual call succeeds
    res1 = client.post("/api/benchmarks/sync")
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1.get("status") == "ok"

    # Second manual call within 60s immediately returns 429
    res2 = client.post("/api/benchmarks/sync")
    assert res2.status_code == 429
    assert "Retry-After" in res2.headers
    retry_header = int(res2.headers["Retry-After"])
    assert 1 <= retry_header <= 60
    data2 = res2.json()
    assert "retry_after" in data2 or "Retry in" in str(data2.get("detail", ""))

    # Test GET /api/benchmarks/sources
    res_sources = client.get("/api/benchmarks/sources")
    assert res_sources.status_code == 200
    sources_data = res_sources.json()
    assert isinstance(sources_data, list)
    source_names = [s.get("source") for s in sources_data]
    assert "artificial_analysis" in source_names
    assert "livebench" in source_names


# ---------------------------------------------------------------------------
# 10. Background Task Cancellation on Shutdown
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_cancel_benchmark_tasks_graceful():
    """cancel_benchmark_tasks() cleanly cancels any pending background tasks."""
    async def dummy_long_task():
        await asyncio.sleep(100.0)

    loop = asyncio.get_running_loop()
    task = loop.create_task(dummy_long_task())
    benchmarks_sync._background_tasks.add(task)

    assert not task.done()
    await cancel_benchmark_tasks()
    assert task.cancelled() or task.done()
    assert len(benchmarks_sync._background_tasks) == 0


# ---------------------------------------------------------------------------
# 11. Additional Fallback Feeds & Concurrency Hardening (Fix Round 1)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_eq_bench_parsing():
    """EQ-bench parses emotional intelligence metrics and normalizes keys."""
    mock_payload = [
        {"model": "openai/gpt-4o", "eq_score": 78.4, "empathy": 82.1},
        {"model": "anthropic/claude-3-5-sonnet", "eq_score": 83.2, "empathy": 85.0},
    ]

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_payload

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = mock_resp

    records = await fetch_eq_bench(client=mock_client)

    assert len(records) == 2
    r_gpt = next(r for r in records if "gpt-4o" in r.external_id)
    assert r_gpt.source == "eq_bench"
    assert r_gpt.normalized_key == "gpt-4o"
    assert r_gpt.metrics.get("eq_score") == 78.4
    assert r_gpt.metrics.get("empathy") == 82.1


@pytest.mark.asyncio
async def test_litellm_parsing():
    """LiteLLM parses model pricing and context specs, skipping sample_spec."""
    mock_payload = {
        "sample_spec": {},
        "gpt-4o": {
            "max_tokens": 4096,
            "max_input_tokens": 128000,
            "input_cost_per_token": 0.000005,
            "output_cost_per_token": 0.000015,
        },
    }

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_payload

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = mock_resp

    records = await fetch_litellm(client=mock_client)

    assert len(records) == 1
    r = records[0]
    assert r.source == "litellm"
    assert r.external_id == "gpt-4o"
    assert r.normalized_key == "gpt-4o"
    assert r.metrics.get("max_tokens") == 4096.0
    assert r.metrics.get("input_cost_per_token") == 0.000005


@pytest.mark.asyncio
async def test_sync_all_benchmarks_fresh_ttl_skips(monkeypatch):
    """When force_refresh=False, sources within FEED_FRESH_TTL_SECONDS are skipped as 'fresh'."""
    # Seed artificial_analysis and aider as freshly fetched 1 hour ago (within 6h TTL)
    tracker = tracker_mod.tracker
    now = time.time()
    with tracker._lock, tracker._connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO external_feed_quota
            (source, window_start, request_count, last_attempt_at, last_success_at, last_status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("aider", now, 1, now - 3600.0, now - 3600.0, "ok"),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO external_benchmarks
            (source, external_id, normalized_key, payload_json, benchmark_date, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("aider", "cached-model", "cached-model", json.dumps({"pass_rate_2": 80.0}), "2024-11-01", now - 3600.0),
        )

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    # Mock individual fetchers to ensure aider is NOT called
    aider_mock = AsyncMock(return_value=[])
    monkeypatch.setattr(benchmarks_sync, "fetch_aider", aider_mock)
    monkeypatch.setattr(benchmarks_sync, "fetch_artificial_analysis", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_livebench", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_swe_bench", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_evalplus", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_lmarena", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_eq_bench", AsyncMock(return_value=[]))
    monkeypatch.setattr(benchmarks_sync, "fetch_litellm", AsyncMock(return_value=[]))

    summary = await sync_all_benchmarks(force_refresh=False, client=mock_client)

    # Aider should be reported as fresh and cached
    assert summary["sources"]["aider"]["status"] == "fresh"
    assert summary["sources"]["aider"]["cached"] is True
    assert summary["sources"]["aider"]["count"] == 1
    # fetch_aider must NOT have been called
    assert aider_mock.call_count == 0


@pytest.mark.asyncio
async def test_manual_sync_concurrent_cooldown_toctou(monkeypatch):
    """Concurrent manual sync requests avoid TOCTOU: only one enters, the other gets SyncCooldownError."""
    # Simulate a sync that takes a small amount of time
    async def slow_sync(*args, **kwargs):
        await asyncio.sleep(0.05)
        return {"status": "ok", "total_upserted": 1}

    monkeypatch.setattr(benchmarks_sync, "sync_all_benchmarks", slow_sync)

    # Launch two concurrent manual syncs in parallel
    results = await asyncio.gather(
        sync_all_benchmarks_manual(),
        sync_all_benchmarks_manual(),
        return_exceptions=True,
    )

    # Exactly one must succeed and one must be a SyncCooldownError
    successes = [r for r in results if isinstance(r, dict) and r.get("status") == "ok"]
    cooldown_errors = [r for r in results if isinstance(r, SyncCooldownError)]

    assert len(successes) == 1
    assert len(cooldown_errors) == 1
    assert 1.0 <= cooldown_errors[0].retry_after_s <= 60.0

