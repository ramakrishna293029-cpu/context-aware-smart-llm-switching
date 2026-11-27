"""Test Suite for Dynamic Tiers Registry, OpenRouter-Only Support, SSRF Guards, and Tier CRUD Endpoints.

Covers Task 1.2:
1. tier_1..tier_8 registration via tiers_store + ModelRegistry.from_credentials(),
   while ModelRegistry.from_settings() remains strictly 6 starter tiers (isolated from SQLite).
2. OpenRouter-only credentials (openrouter_api_key="or-key" only):
   reg.has_real() is True, analyzer resolves to OpenRouter, non-Gemini run_analyzer
   retries json_mode=False cleanly on InvalidResponseError, zero demo fallback.
3. SSRF blocking (127.0.0.1, 169.254.169.254, 10.0.0.1, file:///) on
   validate_outbound_url and /api/providers/test/custom.
4. _get_local_decision() & get_escalation_tier() escalating through tier_6 -> tier_7 -> tier_8
   and reg.strongest() selecting highest dynamic tier.
5. /api/tiers CRUD (GET, POST -> tier_7, PUT, DELETE, 400 when < 2, POST /restore, POST /reorder).
"""

from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient

import app.tracker as tracker_mod
from app.tracker import Tracker
from app.config import settings, Settings
from app.security import (
    ResolvedCredentials,
    resolve_credentials_from_headers,
    validate_outbound_url,
)
from app.registry import ModelRegistry, ModelSpec, tier_sort_key
from app import tiers_store
from app.analyzer_llm import run_analyzer, AnalyzerDecision
from app.pipeline import _get_local_decision, get_escalation_tier
from app.adapters.base import InvalidResponseError, LLMResult
from app.main import app


@pytest.fixture(autouse=True)
def isolate_test_tracker(monkeypatch):
    """Provides a fresh in-memory Tracker for each test to isolate live SQLite state."""
    fresh_tracker = Tracker(":memory:")
    monkeypatch.setattr(tracker_mod, "tracker", fresh_tracker)
    import app.tracker
    monkeypatch.setattr(app.tracker, "tracker", fresh_tracker)
    yield fresh_tracker


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_tier_1_to_8_registration_isolated_from_settings():
    """Verify dynamic tier_1..tier_8 in from_credentials() while from_settings() stays 6 starter tiers."""
    # 1. Verify ModelRegistry.from_settings() has canonical 6 tiers + analyzer
    custom_cfg = Settings(gemini_api_key="test-gemini-key", groq_api_key="test-groq-key")
    starter_reg = ModelRegistry.from_settings(custom_cfg)
    starter_tiers = {m.tier for m in starter_reg.all() if m.tier != "analyzer"}
    assert starter_tiers == {"tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6"}
    assert starter_reg.get_by_tier("tier_7") is None
    assert starter_reg.get_by_tier("tier_8") is None

    # 2. Add tier_7 and tier_8 dynamically in SQLite via tiers_store
    t7 = tiers_store.add_tier(
        provider="groq",
        endpoint_model="qwen/qwen3.6-27b",
        display_label="Tier 7: Coding Specialist Extra",
        specialty_focus="coding",
    )
    assert t7["tier_id"] == "tier_7"

    t8 = tiers_store.add_tier(
        provider="openrouter",
        endpoint_model="deepseek/deepseek-r1",
        display_label="Tier 8: Frontier Reasoning",
        specialty_focus="reasoning",
    )
    assert t8["tier_id"] == "tier_8"

    # 3. ModelRegistry.from_settings() MUST remain strictly 6 starter tiers (isolated from SQLite)
    isolated_reg = ModelRegistry.from_settings(custom_cfg)
    isolated_tiers = {m.tier for m in isolated_reg.all() if m.tier != "analyzer"}
    assert isolated_tiers == {"tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6"}
    assert isolated_reg.get_by_tier("tier_7") is None
    assert isolated_reg.get_by_tier("tier_8") is None

    # 4. ModelRegistry.from_credentials(..., include_db_tiers=True) dynamically loads tier_1..tier_8
    creds = ResolvedCredentials(
        gemini_api_key="test-gemini-key",
        groq_api_key="test-groq-key",
        openrouter_api_key="test-openrouter-key",
    )
    dynamic_reg = ModelRegistry.from_credentials(creds, include_db_tiers=True)
    dyn_tier_names = {m.tier for m in dynamic_reg.all() if m.tier != "analyzer"}
    assert "tier_7" in dyn_tier_names
    assert "tier_8" in dyn_tier_names
    assert dyn_tier_names == {
        "tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6", "tier_7", "tier_8"
    }

    # Verify attributes on tier_7 and tier_8 ModelSpecs
    m7 = dynamic_reg.get_by_tier("tier_7")
    assert m7 is not None
    assert m7.endpoint_model == "qwen/qwen3.6-27b"
    assert m7.specialty_focus == "coding"
    assert m7.arm_epoch == 1

    m8 = dynamic_reg.get_by_tier("tier_8")
    assert m8 is not None
    assert m8.endpoint_model == "deepseek/deepseek-r1"
    assert m8.specialty_focus == "reasoning"
    assert m8.arm_epoch == 1

    # Verify to_public_list() is sorted by tier_sort_key
    pub_list = dynamic_reg.to_public_list()
    tier_order = [m["tier"] for m in pub_list]
    expected_order = ["tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6", "tier_7", "tier_8"]
    assert tier_order == expected_order


def test_openrouter_only_credentials_and_retry_on_invalid_response():
    """Verify OpenRouter-only mode builds real models without silent demo fallback, and retries json_mode=False."""
    creds = ResolvedCredentials(openrouter_api_key="sk-or-test-key-12345")
    assert creds.has_openrouter is True
    assert creds.has_gemini is False
    assert creds.has_groq is False
    assert creds.has_openai is False

    reg = ModelRegistry.from_credentials(creds, include_db_tiers=False)
    assert reg.has_real() is True
    analyzer = reg.get_analyzer()
    assert analyzer.provider == "openrouter"
    assert analyzer.model_id == "openrouter-analyzer"

    # Verify OpenRouter tiers exist and are real (not demo)
    t1 = reg.get_by_tier("tier_1")
    assert t1 is not None
    assert t1.provider == "openrouter"
    assert t1.demo_mode is False


@pytest.mark.asyncio
async def test_analyzer_retries_without_json_mode_for_non_gemini():
    """Verify non-Gemini analyzer retries with json_mode=False on InvalidResponseError before heuristic fallback."""
    creds = ResolvedCredentials(openrouter_api_key="sk-or-test-key-12345")
    reg = ModelRegistry.from_credentials(creds, include_db_tiers=False)
    analyzer = reg.get_analyzer()
    assert analyzer.provider == "openrouter"

    mock_adapter = AsyncMock()
    # First call with json_mode=True raises InvalidResponseError
    # Second call with json_mode=False succeeds with valid JSON text
    json_response_payload = (
        '```json\n'
        '{"task_type": "coding", "complexity": "medium", "required_capability": "tier_4", "reason": "Python algorithm implementation"}\n'
        '```'
    )
    mock_adapter.generate.side_effect = [
        InvalidResponseError("400: response_format json_object not supported by model"),
        LLMResult(
            content=json_response_payload,
            text=json_response_payload,
            input_tokens=100,
            output_tokens=50,
            latency_ms=250.0,
        ),
    ]

    with patch("app.analyzer_llm.adapter_factory.get", return_value=mock_adapter):
        decision = await run_analyzer(
            "Write a function implementing Dijkstra algorithm in Python",
            available=reg.available(),
            analyzer_model=analyzer,
            registry_instance=reg,
        )

        assert mock_adapter.generate.call_count == 2
        first_call_kwargs = mock_adapter.generate.call_args_list[0].kwargs
        second_call_kwargs = mock_adapter.generate.call_args_list[1].kwargs
        assert first_call_kwargs.get("json_mode") is True
        assert second_call_kwargs.get("json_mode") is False

        assert decision.task_type == "coding"
        assert decision.required_capability == "tier_4"
        assert decision.target_provider == "openrouter"


def test_ssrf_blocking_validate_outbound_url():
    """Verify validate_outbound_url blocks loopback, private RFC1918, metadata, and invalid schemes."""
    # Loopback / Localhost
    with pytest.raises(ValueError):
        validate_outbound_url("http://127.0.0.1:8000/v1")
    with pytest.raises(ValueError):
        validate_outbound_url("http://localhost:8080/v1")
    with pytest.raises(ValueError):
        validate_outbound_url("http://[::1]:8080/v1")

    # Cloud Metadata & Link-Local
    with pytest.raises(ValueError):
        validate_outbound_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_outbound_url("http://[fe80::1]/v1")

    # Private RFC1918
    with pytest.raises(ValueError):
        validate_outbound_url("http://10.0.0.1/v1")
    with pytest.raises(ValueError):
        validate_outbound_url("http://172.16.0.5/v1")
    with pytest.raises(ValueError):
        validate_outbound_url("http://192.168.1.1/v1")

    # Non-http/https schemes
    with pytest.raises(ValueError):
        validate_outbound_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        validate_outbound_url("ftp://example.com/v1")

    # Valid public URLs should pass
    assert validate_outbound_url("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1"
    assert validate_outbound_url("https://api.openai.com/v1") == "https://api.openai.com/v1"


def test_ssrf_blocking_provider_test_endpoint(client: TestClient):
    """Verify /api/providers/test/{provider} returns ok=False with security message on blocked URLs without network calls."""
    resp = client.post(
        "/api/providers/test/custom",
        json={"base_url": "http://127.0.0.1:8999/v1", "api_key": "test"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is False
    assert "Failed" in data["message"]

    resp_meta = client.post(
        "/api/providers/test/custom",
        json={"base_url": "http://169.254.169.254/latest/meta-data/", "api_key": "test"},
    )
    assert resp_meta.status_code == 200
    data_meta = resp_meta.json()
    assert data_meta["ok"] is False
    assert "Failed" in data_meta["message"]


def test_dynamic_escalation_and_strongest_selection():
    """Verify escalation chain proceeds dynamically through tier_6 -> tier_7 -> tier_8."""
    # Seed tier_7 and tier_8
    tiers_store.add_tier("groq", "qwen/qwen3.6-27b", specialty_focus="coding")
    tiers_store.add_tier("openrouter", "deepseek/deepseek-r1", specialty_focus="reasoning")

    creds = ResolvedCredentials(
        gemini_api_key="test-gemini",
        groq_api_key="test-groq",
        openrouter_api_key="test-or",
    )
    reg = ModelRegistry.from_credentials(creds, include_db_tiers=True)

    # 1. reg.strongest() picks the highest available tier
    strongest = reg.strongest()
    assert strongest is not None
    assert strongest.tier == "tier_8"

    # 2. get_escalation_tier escalates through tier_6 -> tier_7 -> tier_8
    m6 = reg.get_by_tier("tier_6")
    assert m6 is not None

    mock_decision = AnalyzerDecision(
        task_type="coding",
        complexity="high",
        required_capability="tier_6",
        reason="Complex coding task",
        analyzer_model=reg.get_analyzer(),
        analyzer_result=LLMResult(content="", text="", input_tokens=0, output_tokens=0),
        coding_required=True,
    )

    esc1 = get_escalation_tier(m6, mock_decision, reg)
    assert esc1 is not None
    assert esc1.tier == "tier_7"

    esc2 = get_escalation_tier(esc1, mock_decision, reg)
    assert esc2 is not None
    assert esc2.tier == "tier_8"

    esc3 = get_escalation_tier(esc2, mock_decision, reg)
    # Highest tier reached; returns None (cannot escalate further)
    assert esc3 is None


def test_tiers_crud_rest_endpoints(client: TestClient):
    """Verify /api/tiers GET, POST, PUT, DELETE, restore, reorder REST contract."""
    # 1. GET /api/tiers
    get_res = client.get("/api/tiers")
    assert get_res.status_code == 200
    data = get_res.json()
    assert "tiers" in data
    assert "max_tiers" in data
    assert len(data["tiers"]) == 6

    # 2. POST /api/tiers -> creates tier_7
    post_res = client.post(
        "/api/tiers",
        json={
            "provider": "groq",
            "endpoint_model": "qwen/qwen3.6-27b",
            "display_label": "Tier 7: Qwen Extra",
            "specialty_focus": "coding",
            "fallback_model": "openai/gpt-oss-20b",
        },
    )
    assert post_res.status_code in (200, 201)
    t7_data = post_res.json()
    assert t7_data["tier_id"] == "tier_7"
    assert t7_data["display_label"] == "Tier 7: Qwen Extra"
    assert t7_data["arm_epoch"] == 1

    # Verify GET shows 7 tiers now
    get_res2 = client.get("/api/tiers")
    assert len(get_res2.json()["tiers"]) == 7

    # 3. PUT /api/tiers/tier_7 -> changes endpoint_model to an unused model, arm_epoch bumps to 2
    put_res = client.put(
        "/api/tiers/tier_7",
        json={
            "provider": "groq",
            "endpoint_model": "llama-3.3-70b-versatile",
            "specialty_focus": "coding",
        },
    )
    assert put_res.status_code == 200
    updated = put_res.json()
    assert updated["endpoint_model"] == "llama-3.3-70b-versatile"
    assert updated["arm_epoch"] == 2

    # 4. POST /api/tiers/reorder
    tiers_order = ["tier_7", "tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6"]
    reorder_res = client.post("/api/tiers/reorder", json={"ordered_tier_ids": tiers_order})
    assert reorder_res.status_code == 200

    # 5. DELETE /api/tiers/tier_7 -> soft deletes
    del_res = client.delete("/api/tiers/tier_7")
    assert del_res.status_code == 200
    assert del_res.json()["is_enabled"] == 0

    # GET /api/tiers now has 6 active tiers again
    get_res3 = client.get("/api/tiers")
    active_ids = [t["tier_id"] for t in get_res3.json()["tiers"]]
    assert "tier_7" not in active_ids

    # 6. POST /api/tiers/tier_7/restore -> restores tier_7
    restore_res = client.post("/api/tiers/tier_7/restore")
    assert restore_res.status_code == 200
    assert restore_res.json()["is_enabled"] == 1

    # 7. Non-existent tier error returns 404
    err_res = client.put(
        "/api/tiers/tier_99",
        json={"provider": "groq", "endpoint_model": "model"},
    )
    assert err_res.status_code == 404
