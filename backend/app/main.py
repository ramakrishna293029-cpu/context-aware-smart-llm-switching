"""FastAPI Application: Context-Aware Smart LLM Switching for Cost & Performance Optimization.

System Architecture:
  Analyzer: Gemini 3.1 Flash-Lite
  6 Response Model Tiers:
    - Tier 1: Gemini 3.5 Flash-Lite
    - Tier 2: Groq GPT-OSS 20B
    - Tier 3: Gemini 3.6 Flash
    - Tier 4: Groq Qwen3.8 27B
    - Tier 5: Groq GPT-OSS 120B
    - Tier 6: Gemini 3.8 Flash (resilient fallback: gemini-3.5-flash)
"""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import math
import numpy as np
import os
import sqlite3
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

from .adapters.base import (
    LLMAdapterError,
    LLMResult,
    adapter_factory,
)
from .adapters.gemini import GeminiAdapter
from .adapters.mock import MockAdapter
from .adapters.openai import OpenAICompatibleAdapter
from .analyzer_llm import AnalyzerDecision
from .analyzer_llm import clear_routing_cache
from .config import settings
from .context import build_messages, estimate_tokens
from .documents import DocumentValidationError, document_service
from .eligibility import eligibility_filter
from .features import feature_extractor
from .linucb import linucb_router
from .pipeline import (
    _get_local_decision,
    check_spend_budgets,
    clear_completion_cache,
    compute_cost as _compute_cost,
    compute_baseline_cost as _compute_baseline_cost,
    execute_with_fallback as _execute_with_fallback,
    expected_request_cost,
    iter_chat_sse,
    run_unary_chat,
)
from .registry import ModelRegistry, ModelSpec, registry as default_registry, tier_sort_key
from .router import STRATEGIES
from .schemas import (
    AnalyzerInfo,
    AnalyzeRequest,
    AnalyzeResponse,
    BenchmarkComparisonItem,
    BenchmarkResult,
    BenchmarkRunRequest,
    CandidateInfo,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    ModelInfo,
    ProviderHealthResponse,
    ProviderStatusItem,
    ProviderTestResponse,
    RoutePreviewRequest,
    TierCreateRequest,
    TierAssignRequest,
    TierReorderRequest,
    AutoOptimizeRequest,
)
from .security import (
    ResolvedCredentials,
    resolve_request_credentials,
    validate_outbound_url,
    is_trusted_proxy,
)
from . import benchmarks_sync
from . import capability_profiler
from . import openrouter_catalog
from . import tiers_store
from .tracker import estimate_cost_usd, tracker

STATIC_DIR = Path(settings.static_dir)

logger = logging.getLogger("smart-llm-router")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Lifespan resource loading and pre-warm
    try:
        feature_extractor.extract("warm-up query for linucb feature extractor")
    except Exception as e:
        logger.warning(f"Feature extractor startup warm-up: {e}")
    yield
    # Shutdown: gracefully flush telemetry write queue to SQLite and cancel catalog tasks
    try:
        tracker.flush_sync()
        tracker.stop()
    except Exception as e:
        logger.warning(f"Telemetry graceful flush on shutdown: {e}")
    try:
        linucb_router.save_state()
    except Exception as e:
        logger.warning(f"LinUCB router save_state on lifespan shutdown: {e}")
    try:
        await openrouter_catalog.cancel_background_tasks()
    except Exception as e:
        logger.warning(f"OpenRouter catalog task cancellation on lifespan shutdown: {e}")
    try:
        await benchmarks_sync.cancel_benchmark_tasks()
    except Exception as e:
        logger.warning(f"Benchmarks sync task cancellation on lifespan shutdown: {e}")


app = FastAPI(
    title="Context-Aware Smart LLM Router",
    version="3.0.0",
    description="Context-Aware Smart LLM Switching: Gemini 3.1 Flash-Lite Analyzer + 6 Response Model Tiers",
    lifespan=lifespan,
)

# Register CORS Middleware
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
    )


# Security headers for browser hardening
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "frame-ancestors 'none'"
    )
    return response


# Timing Middleware (Server-Timing header, debug-only, behind ENABLE_SERVER_TIMING env flag, off by default)
@app.middleware("http")
async def add_server_timing_header(request: Request, call_next):
    enabled = (
        os.environ.get("ENABLE_SERVER_TIMING", "").strip().lower() in ("1", "true", "yes")
        or getattr(settings, "enable_server_timing", False)
    )
    if not enabled:
        return await call_next(request)

    t_start = time.perf_counter()
    response = await call_next(request)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    stages = getattr(request.state, "stage_timings", {})
    timing_parts = []
    for stage_name, dur_ms in stages.items():
        timing_parts.append(f"{stage_name};dur={dur_ms:.2f}")
    if "total" not in stages:
        timing_parts.append(f"app;dur={total_ms:.2f}")

    if timing_parts:
        response.headers["Server-Timing"] = ", ".join(timing_parts)
    return response

# Register Adapters in Factory
gemini_adapter = GeminiAdapter()
openai_adapter = OpenAICompatibleAdapter("openai")
openrouter_adapter = OpenAICompatibleAdapter("openrouter")
groq_adapter = OpenAICompatibleAdapter("groq")
custom_adapter = OpenAICompatibleAdapter("custom")
mock_adapter = MockAdapter()

adapter_factory.register(gemini_adapter)
adapter_factory.register(openai_adapter)
adapter_factory.register(openrouter_adapter)
adapter_factory.register(groq_adapter)
adapter_factory.register(custom_adapter)
adapter_factory.register(mock_adapter)
adapter_factory.set_default(gemini_adapter)

# Initialize LinUCB state & warm-start priors
@app.on_event("startup")
async def startup_event():
    try:
        linucb_router.load_state()
    except Exception as exc:
        logger.warning(f"Could not load LinUCB state: {exc}")
    try:
        active_models = default_registry.available()
        # Ensure any newly registered or unpulled arm gets canonical domain priors
        linucb_router.warm_start_defaults(active_models=active_models)
        linucb_router.save_state()
        logger.info("LinUCB router verified: all active core tiers seeded with domain priors.")
    except Exception as exc:
        logger.warning(f"Could not verify or persist warm-start state: {exc}")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down adapters and releasing HTTP connection pools...")
    try:
        await openrouter_catalog.cancel_background_tasks()
    except Exception as e:
        logger.warning(f"OpenRouter catalog task cancellation on shutdown event: {e}")
    try:
        await benchmarks_sync.cancel_benchmark_tasks()
    except Exception as e:
        logger.warning(f"Benchmarks sync task cancellation on shutdown event: {e}")
    await adapter_factory.aclose()

# Rate Limiting State
_rate_hits: Dict[str, List[float]] = defaultdict(list)
_rate_hits_lock = threading.Lock()
_RATE_MAX = 60  # max requests per minute per IP
_RATE_WINDOW = 60.0


# ---------------------------------------------------------------------------
# Request Payloads
# ---------------------------------------------------------------------------
class ProviderTestPayload(BaseModel):
    provider: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def _check_rate_limit(request: Optional[Request] = None):
    """Enforces client IP rate limit with trusted proxy check."""
    if request is None:
        return
    max_rate = int(os.environ.get("RATE_LIMIT_MAX_PER_MINUTE", str(_RATE_MAX)))
    if max_rate <= 0:
        return
    direct_ip = request.client.host if request.client else "testclient"
    if is_trusted_proxy(direct_ip, settings.trusted_proxies):
        client_ip = (
            request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or direct_ip
        )
    else:
        client_ip = direct_ip
    now = time.monotonic()
    with _rate_hits_lock:
        hits = _rate_hits[client_ip]
        _rate_hits[client_ip] = [t for t in hits if now - t < _RATE_WINDOW]
        if len(_rate_hits[client_ip]) >= max_rate:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please slow down.")
        _rate_hits[client_ip].append(now)


def _check_daily_budget():
    """Enforces daily and monthly spending caps if configured."""
    if getattr(tracker, "_budget_cache", None) is not None:
        if (
            tracker._budget_cache.get("daily_budget_usd") != getattr(settings, "daily_budget_usd", 0.0)
            or tracker._budget_cache.get("monthly_budget_usd") != getattr(settings, "monthly_budget_usd", 0.0)
        ):
            tracker._budget_cache = None
    check_spend_budgets()


def _get_request_context(request: Optional[Request] = None) -> tuple[ResolvedCredentials, ModelRegistry]:
    """Extracts credentials and builds dynamic request-scoped ModelRegistry."""
    creds = resolve_request_credentials(request, settings)
    reg = ModelRegistry.from_credentials(creds, settings, include_db_tiers=True)
    return creds, reg


# ---------------------------------------------------------------------------
# Public Endpoints
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Context-Aware Smart LLM Switching API is running.", "docs": "/docs"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health(request: Request):
    creds, reg = _get_request_context(request)
    response_tiers = [m for m in reg.available() if m.tier != "analyzer"]
    tier_count = len(response_tiers)
    tiers_dict = {}
    for m in reg.available():
        tiers_dict[m.tier] = m.endpoint_model
    if "analyzer" not in tiers_dict:
        tiers_dict["analyzer"] = settings.gemini_analyzer_model

    return {
        "status": "ok",
        "mode": "real" if reg.has_real() else "demo",
        "architecture": f"Context-Aware Smart LLM Switching (Disjoint LinUCB Contextual Router + {tier_count} Response Model Tiers)",
        "version": "3.0.0",
        "models_count": tier_count,
        "providers": {
            "gemini": creds.has_gemini,
            "groq": creds.has_groq,
            "openrouter": creds.has_openrouter,
            "openai": creds.has_openai,
            "custom": creds.has_custom,
        },
        "tiers": tiers_dict,
    }


@app.get("/api/providers/health", response_model=ProviderHealthResponse)
async def provider_health(request: Request):
    """Performs live connectivity check on each configured provider concurrently using request or server credentials."""
    creds, reg = _get_request_context(request)

    async def _check_gemini():
        if not creds.has_gemini:
            return "gemini", ProviderStatusItem(status="missing_api_key")
        m = reg.get_by_tier("tier_1") or reg.get_analyzer()
        if not m:
            return "gemini", ProviderStatusItem(status="disabled")
        try:
            t0 = time.perf_counter()
            adapter = adapter_factory.get("gemini")
            res = await adapter.generate(m, [ChatMessage(role="user", content="ping")])
            lat = (time.perf_counter() - t0) * 1000.0
            return "gemini", ProviderStatusItem(status="connected", latency_ms=round(lat, 1), model=m.endpoint_model)
        except Exception as e:
            return "gemini", ProviderStatusItem(status="error", error=str(e), model=m.endpoint_model)

    async def _check_groq():
        if not creds.has_groq:
            return "groq", ProviderStatusItem(status="missing_api_key")
        m = reg.get_by_tier("tier_2") or reg.get_by_tier("tier_4") or reg.get_by_tier("tier_5")
        if not m:
            return "groq", ProviderStatusItem(status="disabled")
        try:
            t0 = time.perf_counter()
            adapter = adapter_factory.get("groq")
            res = await adapter.generate(m, [ChatMessage(role="user", content="ping")])
            lat = (time.perf_counter() - t0) * 1000.0
            return "groq", ProviderStatusItem(status="connected", latency_ms=round(lat, 1), model=m.endpoint_model)
        except Exception as e:
            return "groq", ProviderStatusItem(status="error", error=str(e), model=m.endpoint_model)

    async def _check_openrouter():
        if not creds.has_openrouter:
            return "openrouter", ProviderStatusItem(status="missing_api_key")
        m = next((m for m in reg.available() if m.provider == "openrouter"), None)
        if not m:
            return "openrouter", ProviderStatusItem(status="disabled")
        try:
            t0 = time.perf_counter()
            adapter = adapter_factory.get("openrouter")
            res = await adapter.generate(m, [ChatMessage(role="user", content="ping")])
            lat = (time.perf_counter() - t0) * 1000.0
            return "openrouter", ProviderStatusItem(status="connected", latency_ms=round(lat, 1), model=m.endpoint_model)
        except Exception as e:
            return "openrouter", ProviderStatusItem(status="error", error=str(e), model=m.endpoint_model)

    async def _check_openai():
        if not creds.has_openai:
            return "openai", ProviderStatusItem(status="missing_api_key")
        m = reg.get_by_provider_and_tier("openai", "tier_1") or reg.get_by_provider_and_tier("openai", "fast-backup")
        if not m:
            return "openai", ProviderStatusItem(status="disabled")
        try:
            t0 = time.perf_counter()
            adapter = adapter_factory.get("openai")
            res = await adapter.generate(m, [ChatMessage(role="user", content="ping")])
            lat = (time.perf_counter() - t0) * 1000.0
            return "openai", ProviderStatusItem(status="connected", latency_ms=round(lat, 1), model=m.endpoint_model)
        except Exception as e:
            return "openai", ProviderStatusItem(status="error", error=str(e), model=m.endpoint_model)

    async def _check_custom():
        if not creds.has_custom:
            return "custom", None
        m = reg.get_by_provider_and_tier("custom", "custom")
        if not m:
            return "custom", ProviderStatusItem(status="disabled")
        try:
            t0 = time.perf_counter()
            adapter = adapter_factory.get("custom")
            res = await adapter.generate(m, [ChatMessage(role="user", content="ping")])
            lat = (time.perf_counter() - t0) * 1000.0
            return "custom", ProviderStatusItem(status="connected", latency_ms=round(lat, 1), model=m.endpoint_model)
        except Exception as e:
            return "custom", ProviderStatusItem(status="error", error=str(e), model=m.endpoint_model)

    checks = await asyncio.gather(_check_gemini(), _check_groq(), _check_openrouter(), _check_openai(), _check_custom())
    results = {k: v for k, v in checks if v is not None}

    overall = "connected" if any(v.status == "connected" for v in results.values()) else ("missing_api_key" if not creds.has_real_providers else "degraded")

    return ProviderHealthResponse(
        gemini=results.get("gemini", ProviderStatusItem(status="missing_api_key")),
        groq=results.get("groq", ProviderStatusItem(status="missing_api_key")),
        openrouter=results.get("openrouter", ProviderStatusItem(status="missing_api_key")),
        openai=results.get("openai", ProviderStatusItem(status="missing_api_key")),
        custom=results.get("custom"),
        overall_status=overall,
    )


@app.post("/api/providers/test/{provider}", response_model=ProviderTestResponse)
async def test_single_provider(provider: str, request: Request, req: Optional[ProviderTestPayload] = None):
    """Tests a single provider connectivity with optional custom credentials."""
    prov = provider.lower().strip()
    creds, reg = _get_request_context(request)

    api_key = (req.api_key if (req and req.api_key) else None) or creds.get_key_for_provider(prov)
    base_url = (req.base_url if (req and req.base_url) else None) or getattr(settings, f"{prov}_base_url", "")
    model_name = (req.model if (req and req.model) else None)

    if not model_name:
        spec = reg.get_by_provider_and_tier(prov, "tier_1") or reg.get_by_provider_and_tier(prov, "tier_2") or reg.get_analyzer()
        model_name = spec.endpoint_model if spec else "default"

    # Outbound URL security validation (SSRF defense)
    if req and req.base_url:
        try:
            validate_outbound_url(req.base_url)
        except Exception as exc:
            return ProviderTestResponse(
                ok=False,
                message=f"Failed security validation: {exc}",
                latency_ms=0.0,
                model=model_name or "default",
            )

    test_spec = ModelSpec(
        model_id=f"{prov}-test",
        name=f"Test {prov}",
        provider=prov,
        endpoint_model=model_name,
        api_key=api_key or "",
        base_url=base_url or "",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.1,
        expected_latency_ms=300,
        quality=0.8,
        reasoning=0.8,
        coding=0.8,
        context_window=32768,
        tier="test",
        demo_mode=(not api_key and prov != "custom"),
        custom_endpoint=(prov == "custom"),
    )

    t0 = time.perf_counter()
    try:
        adapter = adapter_factory.get(prov)
        res = await adapter.generate(test_spec, [ChatMessage(role="user", content="Ping")])
        lat = (time.perf_counter() - t0) * 1000.0
        return ProviderTestResponse(ok=True, message=f"Connected successfully to {prov} ({model_name})", latency_ms=round(lat, 1), model=model_name)
    except Exception as exc:
        lat = (time.perf_counter() - t0) * 1000.0
        return ProviderTestResponse(ok=False, message=f"Failed to connect to {prov}: {exc}", latency_ms=round(lat, 1), model=model_name)


def _enrich_models_capabilities(models: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not models:
        return models
    profiles = capability_profiler.compute_capability_profiles(models)
    prof_map = {p.model_key: p for p in profiles}
    for m in models:
        k = str(m.get("model_id") or m.get("endpoint_model") or "").strip()
        p = prof_map.get(k)
        if not p:
            for pk, pv in prof_map.items():
                if pk and k and (pk in k or k in pk):
                    p = pv
                    break
        if p:
            m["capability_vector"] = p.capabilities
            m["suggested_role"] = p.suggested_role
            m["routing_rationale"] = p.routing_rationale
            m["benchmark_confidence"] = p.benchmark_confidence
            m["pareto_status"] = p.pareto_status
            m["dominated_by"] = p.dominated_by
        else:
            m.setdefault("capability_vector", {d: 0.5 for d in capability_profiler.CAPABILITY_DIMENSIONS})
            m.setdefault("suggested_role", "General Task Specialist")
            m.setdefault("routing_rationale", "Cold start heuristic - warm-up in progress")
            m.setdefault("benchmark_confidence", "low")
            m.setdefault("pareto_status", "unranked")
            m.setdefault("dominated_by", None)
    return models


@app.get("/api/models")
async def list_models(request: Request):
    creds, reg = _get_request_context(request)
    models = reg.to_public_list()
    enriched = _enrich_models_capabilities(models)
    return {"models": enriched}


@app.get("/api/models/suggest-assignment")
async def suggest_model_assignment(model_id: str, request: Request):
    """Returns suggested tier, role, rationale, confidence, and capability vector for a model."""
    _check_rate_limit(request)
    mid = (model_id or "").strip()
    if not mid:
        raise HTTPException(status_code=422, detail="Missing model_id query parameter")

    profile_data = capability_profiler.get_capability_profile(mid)
    if not profile_data:
        model_dict = {
            "model_id": mid,
            "supports_tools": True,
        }
        profiles = capability_profiler.compute_capability_profiles([model_dict])
        if profiles:
            profile_data = profiles[0].to_dict()
            capability_profiler.save_capability_profile(profiles[0])

    if not profile_data:
        raise HTTPException(status_code=404, detail=f"Model '{mid}' not found")

    caps = profile_data.get("capabilities", {})
    top_dim = max(capability_profiler.CAPABILITY_DIMENSIONS, key=lambda d: caps.get(d, 0.0))
    if top_dim == "fast_routine":
        suggested_tier = "tier_1"
    elif top_dim in ("deep_reasoning", "architecture_synthesis"):
        suggested_tier = "tier_6"
    elif top_dim == "coding":
        suggested_tier = "tier_4"
    elif top_dim == "math_logic":
        suggested_tier = "tier_5"
    elif top_dim == "agentic_tool_use":
        suggested_tier = "tier_3"
    else:
        suggested_tier = "tier_2"

    return {
        "model_id": mid,
        "suggested_tier": suggested_tier,
        "suggested_role": profile_data.get("suggested_role"),
        "routing_rationale": profile_data.get("routing_rationale"),
        "confidence": profile_data.get("benchmark_confidence"),
        "capability_vector": caps,
        "pareto_status": profile_data.get("pareto_status", "unranked"),
        "dominated_by": profile_data.get("dominated_by"),
    }



@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest, request: Request):
    """Analyze query and preview routing candidates using LinUCB & hard constraints."""
    _check_rate_limit(request)
    creds, reg = _get_request_context(request)
    strategy = req.strategy if req.strategy in STRATEGIES else "balanced"
    available = reg.available()

    if "FAIL-ANALYZER" in req.query:
        raise HTTPException(status_code=502, detail="Analyzer error: simulated outage")

    t0 = time.perf_counter()
    decision = _get_local_decision(req.query, history=req.history, available=available)
    x_t = feature_extractor.extract(req.query, history=req.history if decision.context_required else None)

    in_tok = estimate_tokens(req.query) + (
        sum(estimate_tokens(m.content if hasattr(m, "content") else str(m)) for m in (req.history or []))
        if decision.context_required
        else 0
    )
    out_tok = min(512, getattr(settings, "default_max_output_tokens", 512))
    candidate_models = [m for m in available if m.tier != "analyzer"] or available
    eligible_set = eligibility_filter.filter(
        models=candidate_models,
        estimated_input_tokens=in_tok,
        estimated_output_tokens=out_tok,
    )
    if eligible_set.eligible_count == 0:
        raise HTTPException(status_code=503, detail="No eligible models available.")

    bandit_decision = linucb_router.route(
        x_t,
        eligible_set.eligible_models,
        strategy=strategy,
        task_type=decision.task_type,
        complexity=decision.complexity,
    )
    primary_model = bandit_decision.selected_model
    candidates_list = [
        CandidateInfo(
            model_id=m.model_id,
            name=m.name,
            provider=m.provider,
            tier=m.tier,
            total=round(bandit_decision.scores[m.model_id].ucb_score, 4),
            expected_cost_usd=round(expected_request_cost(m, in_tok), 6),
            expected_latency_ms=round(m.expected_latency_ms, 1),
            selected=(m.model_id == primary_model.model_id),
            factors={
                "ucb_score": bandit_decision.scores[m.model_id].ucb_score,
                "expected_reward": bandit_decision.scores[m.model_id].expected_reward,
                "uncertainty": bandit_decision.scores[m.model_id].uncertainty,
                "pull_count": float(bandit_decision.scores[m.model_id].pull_count),
                "quality_suitability": m.quality,
                "reasoning_compatibility": m.reasoning,
                "coding_compatibility": m.coding,
            },
        )
        for m in [primary_model] + bandit_decision.fallback_chain
    ]
    analyzer_lat = (time.perf_counter() - t0) * 1000.0

    return AnalyzeResponse(
        analyzer=decision.to_analyzer_info(cost_usd=0.0),
        candidates=candidates_list,
        strategy=strategy,
    )


@app.post("/api/route/preview")
@app.get("/api/route/preview")
async def route_preview(
    request: Request,
    req: Optional[RoutePreviewRequest] = None,
    query: Optional[str] = None,
    strategy: Optional[str] = "balanced",
    max_budget_usd: Optional[float] = None,
    alpha: Optional[float] = None,
):
    """LinUCB route preview: evaluates hard constraints and upper confidence bounds without invoking model."""
    _check_rate_limit(request)
    creds, reg = _get_request_context(request)

    prompt_query = req.query if (req and req.query) else (query or "")
    if not prompt_query:
        raise HTTPException(status_code=422, detail="query parameter is required")

    prompt_history = req.history if req else []
    budget_cap = req.max_budget_usd if req else max_budget_usd
    alpha_override = req.alpha if req else alpha
    doc_ids = list(getattr(req, "document_ids", None) or []) if req else []

    doc_tokens = 0
    doc_mode = None
    if doc_ids:
        try:
            docs = document_service.get_documents_by_ids(doc_ids, include_text=False)
            doc_tokens = sum(int(d.get("token_count") or 0) for d in docs)
            doc_mode = "rag_chunks" if doc_tokens > settings.rag_fallback_threshold_tokens else "full_text"
        except DocumentValidationError as e:
            raise HTTPException(status_code=e.status_code, detail=e.message)

    # 1. Feature extraction
    x_t = feature_extractor.extract(prompt_query, history=prompt_history)

    # 2. Token estimation (includes attached documents)
    in_tok = (
        req.estimated_input_tokens
        if (req and req.estimated_input_tokens is not None)
        else (
            estimate_tokens(prompt_query)
            + sum(estimate_tokens(m.content if hasattr(m, "content") else str(m)) for m in prompt_history)
            + doc_tokens
        )
    )
    out_tok = (
        req.estimated_output_tokens
        if (req and req.estimated_output_tokens is not None)
        else min(512, getattr(settings, "default_max_output_tokens", 512))
    )

    # 3. Hard-constraint eligibility filter (with benchmark long-context criteria)
    available = reg.available()
    candidate_models = [m for m in available if m.tier != "analyzer"] or available
    eligible_set = eligibility_filter.filter(
        models=candidate_models,
        estimated_input_tokens=in_tok,
        estimated_output_tokens=out_tok,
        max_budget_usd=budget_cap,
        enforce_long_context_benchmark=True,
    )
    if eligible_set.eligible_count == 0 and doc_ids and doc_tokens > 0:
        # Preview hybrid RAG mode when no single model accepts full raw document size
        rag_tok = (
            estimate_tokens(prompt_query)
            + sum(estimate_tokens(m.content if hasattr(m, "content") else str(m)) for m in prompt_history)
            + min(12000, doc_tokens)
        )
        eligible_set = eligibility_filter.filter(
            models=candidate_models,
            estimated_input_tokens=rag_tok,
            estimated_output_tokens=out_tok,
            max_budget_usd=budget_cap,
            enforce_long_context_benchmark=True,
        )
        if eligible_set.eligible_count > 0:
            doc_mode = "rag_chunks"
            in_tok = rag_tok

    if eligible_set.eligible_count == 0:
        reasons = "; ".join(
            f"{mid}: {reason}" for mid, reason in eligible_set.ineligible_models.items()
        ) or "No eligible models available."
        is_budget = any(
            "budget" in r.lower() or "cost" in r.lower() or "spend" in r.lower()
            for r in eligible_set.ineligible_models.values()
        )
        status_code = 429 if is_budget else 503
        raise HTTPException(
            status_code=status_code,
            detail={
                "message": f"No eligible models available: {reasons}",
                "eligibility": {
                    "total_evaluated": eligible_set.total_evaluated,
                    "eligible_count": 0,
                    "eligible_models": [],
                    "ineligible_models": eligible_set.ineligible_models,
                },
            },
        )

    # 4. LinUCB Contextual Router
    an_dec = _get_local_decision(prompt_query, history=prompt_history, available=available, document_tokens=doc_tokens, has_documents=bool(doc_ids))
    decision = linucb_router.route(
        x_t,
        eligible_set.eligible_models,
        alpha=alpha_override,
        strategy=strategy,
        task_type=an_dec.task_type,
        complexity=an_dec.complexity,
        estimated_input_tokens=in_tok,
    )
    selected_model = decision.selected_model
    fallback_chain = decision.fallback_chain

    # Sticky Conversation Pinning with Context Awareness
    conv_id = getattr(req, "conversation_id", None) if req else None
    if conv_id:
        try:
            pin = tiers_store.get_or_set_conversation_pin(conv_id)
            is_specialized = an_dec.task_type in ("coding", "reasoning", "agentic", "creative", "analysis", "math")
            is_escalated = an_dec.complexity in ("medium", "hard", "frontier")
            if an_dec.context_required and not doc_ids and not (is_specialized or is_escalated) and pin and pin.get("tier_id"):
                pinned_match = None
                for m in eligible_set.eligible_models:
                    if m.tier == pin["tier_id"]:
                        safe_win = getattr(m, "benchmark_safe_context_window", m.context_window)
                        if in_tok + out_tok <= safe_win:
                            pinned_match = m
                        break
                if pinned_match:
                    selected_model = pinned_match
                    fallback_chain = [m for m in eligible_set.eligible_models if m.model_id != selected_model.model_id]
                else:
                    tiers_store.get_or_set_conversation_pin(
                        conv_id,
                        tier_id=selected_model.tier,
                        model_key=f"{selected_model.provider}:{selected_model.endpoint_model}",
                        arm_epoch=getattr(selected_model, "arm_epoch", 1) or 1,
                    )
            else:
                tiers_store.get_or_set_conversation_pin(
                    conv_id,
                    tier_id=selected_model.tier,
                    model_key=f"{selected_model.provider}:{selected_model.endpoint_model}",
                    arm_epoch=getattr(selected_model, "arm_epoch", 1) or 1,
                )
        except Exception:
            pass

    scores_dict = {
        mid: {
            "model_id": mid,
            "ucb_score": round(score.ucb_score, 4),
            "expected_reward": round(score.expected_reward, 4),
            "uncertainty": round(score.uncertainty, 4),
            "pull_count": score.pull_count,
        }
        for mid, score in decision.scores.items()
    }

    candidate_arm_scores = [
        {
            "model_id": mid,
            "ucb_score": round(score.ucb_score, 4),
            "expected_reward": round(score.expected_reward, 4),
            "uncertainty": round(score.uncertainty, 4),
            "pull_count": score.pull_count,
            "selected": mid == selected_model.model_id,
        }
        for mid, score in decision.scores.items()
    ]

    return {
        "feature_vector": x_t.tolist(),
        "selected_model": {
            "model_id": selected_model.model_id,
            "name": selected_model.name,
            "provider": selected_model.provider,
            "tier": selected_model.tier,
        },
        "fallback_chain": [
            {
                "model_id": m.model_id,
                "name": m.name,
                "provider": m.provider,
                "tier": m.tier,
            }
            for m in fallback_chain
        ],
        "bandit_score": decision.scores[selected_model.model_id].ucb_score,
        "expected_reward": decision.scores[selected_model.model_id].expected_reward,
        "uncertainty": decision.scores[selected_model.model_id].uncertainty,
        "scores": scores_dict,
        "candidate_arm_scores": candidate_arm_scores,
        "eligibility": {
            "total_evaluated": eligible_set.total_evaluated,
            "eligible_count": eligible_set.eligible_count,
            "eligible_models": [m.model_id for m in eligible_set.eligible_models],
            "ineligible_models": eligible_set.ineligible_models,
        },
        "estimated_tokens": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "document_tokens": doc_tokens,
            "document_mode": doc_mode,
        },
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    """Unary chat endpoint: executes query with context management, routing, Box 6 quality check & escalation."""
    _check_rate_limit(request)
    creds, reg = _get_request_context(request)
    return await run_unary_chat(
        req.query,
        req.history,
        req.strategy,
        reg,
        deadline_ms=getattr(req, "deadline_ms", None),
        max_budget_usd=getattr(req, "max_budget_usd", None),
        session_last_model_id=getattr(req, "session_last_model_id", None),
        conversation_id=getattr(req, "conversation_id", None),
        document_ids=getattr(req, "document_ids", None),
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """SSE Streaming endpoint emitting typed events: analyzer -> routing -> reasoning_delta -> delta -> done."""
    _check_rate_limit(request)
    creds, reg = _get_request_context(request)

    async def event_generator():
        async for evt in iter_chat_sse(
            req.query,
            req.history,
            req.strategy,
            reg,
            disconnected=request.is_disconnected,
            deadline_ms=getattr(req, "deadline_ms", None),
            max_budget_usd=getattr(req, "max_budget_usd", None),
            session_last_model_id=getattr(req, "session_last_model_id", None),
            conversation_id=getattr(req, "conversation_id", None),
            document_ids=getattr(req, "document_ids", None),
        ):
            yield f"data: {json.dumps(evt)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.post("/api/feedback", response_model=FeedbackResponse)
async def feedback(req: FeedbackRequest):
    ok = tracker.record_feedback(req.request_id, req.rating)
    if not ok:
        raise HTTPException(status_code=404, detail="Request not found.")
    
    # Train LinUCB bandit arm with explicit human feedback
    req_row = tracker.get_request(req.request_id)
    if req_row:
        model_id = req_row.get("selected_model_id") or req_row.get("selected_model")
        query = req_row.get("query")
        if model_id and query:
            try:
                # Use stored feature vector if available; otherwise extract
                if req_row.get("feature_vector") and isinstance(req_row["feature_vector"], (list, tuple)):
                    x_t = np.array(req_row["feature_vector"], dtype=np.float64)
                else:
                    x_t = feature_extractor.extract(query)
                reward = 1.0 if req.rating == 1 else -1.0
                
                # Resolve to active LinUCB arm key if needed
                arm_key = model_id
                if arm_key not in linucb_router.arms:
                    for k in linucb_router.arms.keys():
                        if model_id in k or k.endswith(f"-{model_id}"):
                            arm_key = k
                            break

                linucb_router.update(arm_key, x_t, reward)
                linucb_router.save_state()
            except Exception as e:
                logging.getLogger("uvicorn.error").warning(f"Failed to update LinUCB on feedback: {e}")

    return FeedbackResponse(ok=True, message="Feedback recorded.")


@app.get("/api/stats")
@app.get("/api/metrics")
async def stats():
    stats_data = tracker.dashboard_stats()
    bandit_arms = {
        mid: {
            "model_id": mid,
            "pull_count": arm.pull_count,
            "total_reward": round(arm.total_reward, 4),
            "mean_reward": round(arm.total_reward / arm.pull_count, 4) if arm.pull_count > 0 else 0.0,
            "alpha": arm.alpha,
        }
        for mid, arm in linucb_router.arms.items()
    }
    stats_data["bandit_arms"] = bandit_arms
    stats_data["bandit"] = {
        "total_arms": len(bandit_arms),
        "arms": bandit_arms,
        "total_pulls": sum(a.pull_count for a in linucb_router.arms.values()),
    }
    return stats_data


@app.get("/api/requests/{request_id}")
async def request_detail(request_id: int):
    detail = tracker.request_detail(request_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Request not found.")
    return detail


@app.get("/api/history")
async def history(limit: int = 20):
    return tracker.recent_requests(limit=min(max(limit, 1), 100))


@app.get("/api/benchmark/matrix")
async def benchmark_matrix(request: Request):
    """Returns dynamic model comparison matrix with capabilities, latency, and costs."""
    creds, reg = _get_request_context(request)
    models = reg.available()
    return {
        "matrix": [
            {
                "model_id": m.model_id,
                "name": m.name,
                "provider": m.provider,
                "tier": m.tier,
                "quality": m.quality,
                "reasoning": m.reasoning,
                "coding": m.coding,
                "input_price_per_mtok": m.input_price_per_mtok,
                "output_price_per_mtok": m.output_price_per_mtok,
                "expected_latency_ms": m.expected_latency_ms,
                "context_window": m.context_window,
                "fallback_model": m.fallback_model,
            }
            for m in models
        ]
    }


BENCHMARK_DEFAULT_QUERIES = [
    "What is an HTTP request header?",
    "Write a Python function to implement binary search with recursion.",
    "Design a high-throughput, fault-tolerant distributed message broker like Apache Kafka.",
    "Explain the time complexity differences between QuickSort and MergeSort in 2 sentences.",
    "Write a SQL query with window functions to calculate 7-day rolling revenue per customer.",
]
BENCHMARK_MAX_QUERIES = 8


@app.post("/api/benchmark/run", response_model=BenchmarkResult)
async def run_benchmark(req: BenchmarkRunRequest, request: Request):
    """Comparative Experiment: Baseline 1 (Tier 6), Baseline 2 (Static Routing), Smart Router."""
    creds, reg = _get_request_context(request)
    _check_rate_limit(request)
    sample_queries = (req.queries or BENCHMARK_DEFAULT_QUERIES)[:BENCHMARK_MAX_QUERIES]
    if not sample_queries:
        raise HTTPException(status_code=422, detail="At least one benchmark query is required.")

    available = reg.available()
    non_analyzer = sorted(
        [m for m in available if m.tier != "analyzer"],
        key=lambda m: (tier_sort_key(m.tier), m.quality),
    )
    if not non_analyzer:
        raise HTTPException(
            status_code=503,
            detail="Benchmark requires response models in the registry.",
        )

    powerful_model = reg.strongest() or non_analyzer[-1]
    # Resolve baselines dynamically via capabilities and latency rather than hardcoded 6-tier assumptions
    fast_model = min(non_analyzer, key=lambda m: (m.expected_latency_ms, tier_sort_key(m.tier)))
    coding_model = max(non_analyzer, key=lambda m: getattr(m, "coding", 0.8) or 0.8)

    execution_mode = "real" if reg.has_real() else "demo"

    async def _run_baseline(model, query: str):
        adapter = adapter_factory.get_for_model(model)
        messages = build_messages(history=[], query=query, max_tokens=2048, tier=model.tier)
        res = await adapter.generate(model, messages)
        in_tok = res.input_tokens or 0
        out_tok = res.output_tokens or 0
        in_p = model.input_price_per_mtok or 0.0
        out_p = model.output_price_per_mtok or 0.0
        if getattr(res, "cost_usd", None) is not None:
            cost = float(res.cost_usd)
        else:
            cost = (in_tok * in_p + out_tok * out_p) / 1_000_000.0
        return model.name, cost, res.latency_ms

    async def _run_smart(query: str):
        chat_resp = await run_unary_chat(query, [], "balanced", reg)
        model_name = (
            chat_resp.selected_model
            or (chat_resp.model.model_name if chat_resp.model else "LinUCB Router")
        )
        cost = chat_resp.total_cost_usd or 0.0
        lat = chat_resp.total_latency_ms or 0.0
        return model_name, cost, lat, chat_resp.analyzer

    items = []
    b1_total = b1_lat_sum = b2_total = b2_lat_sum = smart_total = smart_lat_sum = 0.0

    for query in sample_queries:
        is_code = any(k in query.lower() for k in ("python", "function", "sql", "code", "algorithm"))
        b2_model = (coding_model if is_code else fast_model) or powerful_model

        b1_r, b2_r, smart_r = await asyncio.gather(
            _run_baseline(powerful_model, query),
            _run_baseline(b2_model, query),
            _run_smart(query),
            return_exceptions=True,
        )

        errors = []
        if isinstance(b1_r, Exception):
            errors.append(f"baseline1: {b1_r}")
            b1_m = powerful_model.name
            b1_cost = 0.0
            b1_lat = 0.0
        else:
            b1_m, b1_cost, b1_lat = b1_r
            b1_cost = b1_cost or 0.0
            b1_lat = b1_lat or 0.0

        if isinstance(b2_r, Exception):
            errors.append(f"baseline2: {b2_r}")
            b2_m = b2_model.name
            b2_cost = 0.0
            b2_lat = 0.0
        else:
            b2_m, b2_cost, b2_lat = b2_r
            b2_cost = b2_cost or 0.0
            b2_lat = b2_lat or 0.0

        if isinstance(smart_r, Exception):
            errors.append(f"smart: {smart_r}")
            smart_name, smart_cost, smart_lat, decision = "Smart Router (Error)", 0.0, 0.0, None
        else:
            smart_name, smart_cost, smart_lat, decision = smart_r
            smart_cost = smart_cost or 0.0
            smart_lat = smart_lat or 0.0

        task_type = decision.task_type if decision else "unknown"
        complexity = decision.complexity if decision else "unknown"

        savings_pct = max(0.0, ((b1_cost - smart_cost) / b1_cost * 100.0)) if b1_cost > 0 else 0.0
        speedup_pct = max(0.0, ((b1_lat - smart_lat) / b1_lat * 100.0)) if b1_lat > smart_lat else 0.0

        b1_total += b1_cost
        b1_lat_sum += b1_lat
        b2_total += b2_cost
        b2_lat_sum += b2_lat
        smart_total += smart_cost
        smart_lat_sum += smart_lat

        items.append(BenchmarkComparisonItem(
            query=query,
            task_type=task_type,
            complexity=complexity,
            baseline1_model=b1_m,
            baseline1_cost_usd=round(b1_cost, 6),
            baseline1_latency_ms=round(b1_lat, 1),
            baseline2_model=b2_m,
            baseline2_cost_usd=round(b2_cost, 6),
            baseline2_latency_ms=round(b2_lat, 1),
            smart_model=smart_name,
            smart_cost_usd=round(smart_cost, 6),
            smart_latency_ms=round(smart_lat, 1),
            smart_savings_percent=round(savings_pct, 1),
            smart_speedup_percent=round(speedup_pct, 1),
            error="; ".join(errors) if errors else None,
        ))

    n = len(items) or 1
    saved_cost = max(0.0, b1_total - smart_total)
    overall_savings_pct = (saved_cost / b1_total * 100.0) if b1_total > 0 else 0.0
    overall_speedup_pct = ((b1_lat_sum - smart_lat_sum) / b1_lat_sum * 100.0) if b1_lat_sum > smart_lat_sum else 0.0

    res = BenchmarkResult(
        total_queries=n,
        baseline1_total_cost_usd=round(b1_total, 6),
        baseline1_avg_latency_ms=round(b1_lat_sum / n, 1),
        baseline2_total_cost_usd=round(b2_total, 6),
        baseline2_avg_latency_ms=round(b2_lat_sum / n, 1),
        smart_total_cost_usd=round(smart_total, 6),
        smart_avg_latency_ms=round(smart_lat_sum / n, 1),
        total_cost_saved_usd=round(saved_cost, 6),
        overall_cost_savings_percent=round(overall_savings_pct, 1),
        overall_speedup_percent=round(overall_speedup_pct, 1),
        items=items,
        execution_mode=execution_mode,
    )

    tracker.record_benchmark(res.model_dump())
    return res


@app.get("/api/settings")
async def get_settings(request: Request):
    creds, reg = _get_request_context(request)
    avail_tiers = [m.tier for m in reg.available() if m.tier != "analyzer"]
    return {
        "analyzer_model": creds.gemini_analyzer_model or settings.gemini_analyzer_model,
        "tier_1_model": creds.gemini_tier1_model or settings.gemini_tier1_model,
        "tier_2_model": creds.groq_tier2_model or settings.groq_tier2_model,
        "tier_3_model": creds.gemini_tier3_model or settings.gemini_tier3_model,
        "tier_4_model": creds.groq_tier4_model or settings.groq_tier4_model,
        "tier_5_model": creds.groq_tier5_model or settings.groq_tier5_model,
        "tier_6_model": creds.gemini_tier6_model or settings.gemini_tier6_model,
        "tier_6_fallback": settings.gemini_tier6_fallback_model,
        "daily_budget_usd": settings.daily_budget_usd,
        "max_cost_per_request": getattr(settings, "max_cost_per_request", 0.0),
        "request_timeout_seconds": settings.request_timeout_seconds,
        "has_gemini_key": creds.has_gemini,
        "has_groq_key": creds.has_groq,
        "has_openrouter_key": creds.has_openrouter,
        "has_openai_key": creds.has_openai,
        "has_custom": creds.has_custom,
        "max_tiers": settings.max_tiers,
        "tiers_count": len(avail_tiers),
        "dynamic_tiers": avail_tiers,
    }


# ---------------------------------------------------------------------------
# Dynamic Tiers Endpoints
# ---------------------------------------------------------------------------
def _enrich_tiers_capabilities(tiers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not tiers:
        return tiers
    models_repr = []
    for t in tiers:
        m = dict(t)
        m["model_id"] = t.get("endpoint_model")
        m["supports_tools"] = True
        models_repr.append(m)
    profiles = capability_profiler.compute_capability_profiles(models_repr)
    prof_map = {p.model_key: p for p in profiles}
    for t in tiers:
        k = str(t.get("endpoint_model") or "").strip()
        p = prof_map.get(k)
        if not p:
            for pk, pv in prof_map.items():
                if pk and k and (pk in k or k in pk):
                    p = pv
                    break
        if p:
            t["suggested_role"] = p.suggested_role
            t["routing_rationale"] = p.routing_rationale
            t["benchmark_confidence"] = p.benchmark_confidence
            t["pareto_status"] = p.pareto_status
            t["capabilities"] = p.capabilities
        else:
            t.setdefault("suggested_role", "General Task Specialist")
            t.setdefault("routing_rationale", "Cold start heuristic - warm-up in progress")
            t.setdefault("benchmark_confidence", "low")
            t.setdefault("pareto_status", "unranked")
            t.setdefault("capabilities", {d: 0.5 for d in capability_profiler.CAPABILITY_DIMENSIONS})
    return tiers


@app.get("/api/tiers")
async def list_tiers(request: Request):
    """Returns currently configured and enabled dynamic tiers along with context criteria metadata."""
    _check_rate_limit(request)
    tiers = tiers_store.list_tiers(include_disabled=False)
    enriched_tiers = _enrich_tiers_capabilities(tiers)
    _, reg = _get_request_context(request)
    models_by_id = {m.model_id: m for m in reg.all()}
    for t in enriched_tiers:
        spec = models_by_id.get(f"{t.get('provider')}-{t.get('tier_id')}")
        criteria = capability_profiler.evaluate_model_context_criteria({
            "model_id": spec.model_id if spec else t.get("tier_id"),
            "provider": t.get("provider"),
            "endpoint_model": t.get("endpoint_model"),
            "context_window": spec.context_window if spec else 131072,
            "quality": spec.quality if spec else 0.85,
        })
        t["benchmark_safe_context_window"] = criteria["benchmark_safe_context_window"]
        t["advertised_context_window"] = criteria["advertised_context_window"]
        t["long_context_retention"] = criteria["long_context_retention"]
        t["context_criteria_warning"] = criteria["warning"]
    return {
        "tiers": enriched_tiers,
        "max_tiers": settings.max_tiers,
    }


@app.post("/api/tiers/auto-optimize")
async def auto_optimize_tiers(req: AutoOptimizeRequest, request: Request):
    """Suggests an optimal progressive hierarchy of distinct models and optionally applies it."""
    _check_rate_limit(request)
    current_tiers = tiers_store.list_tiers(include_disabled=False)
    num_tiers = req.num_tiers or len(current_tiers) or 6

    creds, reg = _get_request_context(request)
    candidate_models = reg.to_public_list()
    try:
        cat_models, _ = openrouter_catalog.load_catalog_from_db()
        candidate_models.extend(cat_models[:30])
    except Exception:
        pass

    # Ensure sufficient unique high-diversity candidates when catalog cache is sparse
    if len(candidate_models) < num_tiers:
        from .registry import KNOWN_MODELS
        for k, vals in KNOWN_MODELS.items():
            prov, ep = k.split(":", 1)
            if prov == "mock" or "analyzer" in ep:
                continue
            candidate_models.append({
                "model_id": k,
                "provider": prov,
                "endpoint_model": ep,
                "quality": vals[0],
                "reasoning": vals[1],
                "coding": vals[2],
                "input_price_per_mtok": vals[3],
                "output_price_per_mtok": vals[4],
                "expected_latency_ms": vals[5],
                "context_window": vals[6],
            })

    suggestion_res = capability_profiler.suggest_tiers(candidate_models, num_tiers=num_tiers)
    suggested_tiers = suggestion_res.get("tiers", [])

    diff = []
    curr_by_order = {t["tier_order"]: t for t in current_tiers}
    for s in suggested_tiers:
        order = s["tier_order"]
        c = curr_by_order.get(order)
        changed = False
        prev_m = None
        prev_p = None
        if c:
            prev_m = c["endpoint_model"]
            prev_p = c["provider"]
            if prev_m != s["endpoint_model"] or prev_p != s["provider"]:
                changed = True
        else:
            changed = True
        diff.append({
            "tier_id": s["tier_id"],
            "tier_order": order,
            "previous_model": prev_m,
            "suggested_model": s["endpoint_model"],
            "previous_provider": prev_p,
            "suggested_provider": s["provider"],
            "changed": changed,
        })

    applied = False
    if req.apply:
        for s in suggested_tiers:
            existing = tiers_store.get_tier(s["tier_id"])
            if existing:
                tiers_store.assign_model(
                    tier_id=s["tier_id"],
                    provider=s["provider"],
                    endpoint_model=s["endpoint_model"],
                    specialty_focus=s.get("specialty_focus", "auto"),
                    allow_swap=True,
                )
            else:
                tiers_store.add_tier(
                    provider=s["provider"],
                    endpoint_model=s["endpoint_model"],
                    display_label=s.get("display_label"),
                    specialty_focus=s.get("specialty_focus", "auto"),
                )
        clear_completion_cache()
        clear_routing_cache()
        applied = True

    return {
        "current": current_tiers,
        "suggested": suggested_tiers,
        "diff": diff,
        "applied": applied,
    }



@app.post("/api/tiers", status_code=201)
async def create_tier(req: TierCreateRequest, request: Request):
    """Adds a new sequential tier, enforcing multi-model uniqueness and max_tiers."""
    _check_rate_limit(request)
    try:
        tier = tiers_store.add_tier(
            provider=req.provider,
            endpoint_model=req.endpoint_model,
            display_label=req.display_label,
            specialty_focus=req.specialty_focus,
            fallback_model=req.fallback_model,
            custom_alias=req.custom_alias,
            max_tiers=settings.max_tiers,
        )
        clear_routing_cache()
        clear_completion_cache()
        return tier
    except tiers_store.DuplicateTierModelError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except sqlite3.IntegrityError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.put("/api/tiers/{tier_id}")
async def update_tier(tier_id: str, req: TierAssignRequest, request: Request):
    """Updates model assignment on an existing tier, rejecting duplicates unless allow_swap=True."""
    _check_rate_limit(request)
    try:
        updated = tiers_store.assign_model(
            tier_id=tier_id,
            provider=req.provider,
            endpoint_model=req.endpoint_model,
            fallback_model=req.fallback_model,
            specialty_focus=req.specialty_focus,
            allow_swap=req.allow_swap,
        )
        clear_routing_cache()
        clear_completion_cache()
        return updated
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except tiers_store.DuplicateTierModelError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/tiers/{tier_id}")
async def delete_tier(tier_id: str, request: Request):
    """Soft-deletes a tier if at least 2 enabled tiers remain."""
    _check_rate_limit(request)
    try:
        deleted = tiers_store.delete_tier(tier_id)
        clear_routing_cache()
        clear_completion_cache()
        return deleted
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/tiers/{tier_id}/restore")
async def restore_tier(tier_id: str, request: Request):
    """Restores a soft-deleted tier, keeping original position."""
    _check_rate_limit(request)
    try:
        restored = tiers_store.restore_tier(tier_id)
        clear_routing_cache()
        clear_completion_cache()
        return restored
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/tiers/reorder")
async def reorder_tiers(req: TierReorderRequest, request: Request):
    """Reorders all tiers by tier_order ASC."""
    _check_rate_limit(request)
    try:
        reordered = tiers_store.reorder_tiers(req.ordered_tier_ids)
        clear_routing_cache()
        clear_completion_cache()
        return {"tiers": reordered}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------------
# OpenRouter SWR Catalog, Sync, Credits & Generation Endpoints
# ---------------------------------------------------------------------------
def _resolve_openrouter_key(request: Request) -> Optional[str]:
    """Resolves OpenRouter API key from request credentials or fallback headers."""
    creds, _ = _get_request_context(request)
    if creds.openrouter_api_key:
        return creds.openrouter_api_key
    header_val = (
        request.headers.get("x-openrouter-key")
        or request.headers.get("x-openrouter-api-key")
        or request.headers.get("openrouter-api-key")
    )
    if header_val and header_val.strip():
        return header_val.strip()
    return None


@app.get("/api/openrouter/models")
async def get_openrouter_models(
    request: Request,
    search: Optional[str] = None,
    free_only: bool = False,
    supports_tools: Optional[bool] = None,
    supports_reasoning: Optional[bool] = None,
    include_meta: bool = True,
    limit: int = 200,
):
    """Returns OpenRouter models with SWR caching, pricing, and capability filters."""
    _check_rate_limit(request)
    api_key = _resolve_openrouter_key(request)

    cat_res = await openrouter_catalog.get_catalog(api_key=api_key)
    raw_models: List[dict] = cat_res.get("models", [])

    filtered: List[dict] = []
    for m in raw_models:
        if free_only and not m.get("is_free"):
            continue
        if not include_meta and m.get("is_meta_router"):
            continue
        if supports_tools is not None and m.get("supports_tools") != supports_tools:
            continue
        if supports_reasoning is not None and m.get("supports_reasoning") != supports_reasoning:
            continue
        if search:
            s = search.lower()
            mid = (m.get("model_id") or "").lower()
            mname = (m.get("name") or "").lower()
            cslug = (m.get("canonical_slug") or "").lower()
            if s not in mid and s not in mname and s not in cslug:
                continue
        filtered.append(m)

    if limit > 0:
        filtered = filtered[:limit]

    # Enrich models with capability metadata
    if filtered:
        profiles = capability_profiler.compute_capability_profiles(filtered)
        prof_map = {p.model_key: p for p in profiles}
        for m in filtered:
            k = str(m.get("model_id") or "").strip()
            p = prof_map.get(k)
            if p:
                m["capabilities"] = p.capabilities
                m["suggested_role"] = p.suggested_role
                m["routing_rationale"] = p.routing_rationale
                m["benchmark_confidence"] = p.benchmark_confidence
                m["pareto_status"] = p.pareto_status
            else:
                m.setdefault("capabilities", {d: 0.5 for d in capability_profiler.CAPABILITY_DIMENSIONS})
                m.setdefault("suggested_role", "General Task Specialist")
                m.setdefault("routing_rationale", "Cold start heuristic - warm-up in progress")
                m.setdefault("benchmark_confidence", "low")
                m.setdefault("pareto_status", "unranked")

    return {
        "models": filtered,
        "count": len(filtered),
        "source": cat_res.get("source"),
        "fetched_at": cat_res.get("fetched_at"),
        "stale": cat_res.get("stale", False),
        "refreshing": cat_res.get("refreshing", False),
        "warning": cat_res.get("warning"),
    }


@app.post("/api/openrouter/sync")
async def sync_openrouter_catalog(request: Request):
    """Manually triggers upstream OpenRouter catalog sync enforcing a 60s cooldown."""
    _check_rate_limit(request)
    api_key = _resolve_openrouter_key(request)

    try:
        res = await openrouter_catalog.sync_catalog_manual(api_key=api_key)
        clear_routing_cache()
        clear_completion_cache()
        return res
    except openrouter_catalog.SyncCooldownError as e:
        retry_after = int(math.ceil(e.retry_after_s))
        raise HTTPException(
            status_code=429,
            detail=str(e),
            headers={"Retry-After": str(retry_after)},
        )
    except Exception as e:
        logger.error(f"Manual OpenRouter sync failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/openrouter/credits")
async def get_openrouter_credits_endpoint(request: Request):
    """Retrieves OpenRouter key usage/limit info and account credits."""
    _check_rate_limit(request)
    api_key = _resolve_openrouter_key(request)
    if not api_key:
        raise HTTPException(status_code=400, detail="OpenRouter API key required")

    try:
        return await openrouter_catalog.get_openrouter_credits(api_key=api_key)
    except Exception as e:
        logger.error(f"Failed to fetch OpenRouter credits: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/openrouter/generation/{generation_id}")
async def get_openrouter_generation_endpoint(generation_id: str, request: Request):
    """Proxies OpenRouter generation telemetry for a specific generation_id."""
    _check_rate_limit(request)
    api_key = _resolve_openrouter_key(request)
    if not api_key:
        raise HTTPException(status_code=400, detail="OpenRouter API key required")

    try:
        return await openrouter_catalog.get_openrouter_generation(
            generation_id=generation_id, api_key=api_key
        )
    except Exception as e:
        logger.error(f"Failed to fetch OpenRouter generation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Document Upload & Management Endpoints (.pdf, .txt, .md)
@app.post("/api/documents", status_code=201)
async def upload_documents(request: Request, files: List[UploadFile] = File(...)):
    """Uploads up to 10 `.pdf`, `.txt`, or `.md` files (max 50 MB each), extracts text, and persists chunks."""
    _check_rate_limit(request)
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")
    if len(files) > settings.max_upload_files_per_request:
        raise HTTPException(
            status_code=413,
            detail=f"Too many files ({len(files)}). Maximum {settings.max_upload_files_per_request} files per request.",
        )

    docs: List[Dict[str, Any]] = []
    for upload in files:
        try:
            meta = await document_service.process_and_store_upload(upload)
            docs.append(meta)
        except DocumentValidationError as e:
            raise HTTPException(status_code=e.status_code, detail=e.message)
        finally:
            try:
                await upload.close()
            except Exception:
                pass
    return {"documents": docs}


@app.get("/api/documents")
async def list_documents_endpoint(request: Request, limit: int = 50):
    """Lists active non-expired uploaded document metadata."""
    _check_rate_limit(request)
    return {"documents": document_service.list_documents(limit=limit)}


@app.get("/api/documents/{doc_id}")
async def get_document_endpoint(doc_id: str, request: Request):
    """Retrieves metadata and preview for an uploaded document."""
    _check_rate_limit(request)
    doc = document_service.get_document(doc_id, include_text=False)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found or expired.")
    return doc


@app.delete("/api/documents/{doc_id}")
async def delete_document_endpoint(doc_id: str, request: Request):
    """Deletes an uploaded document from persistence."""
    _check_rate_limit(request)
    deleted = document_service.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"deleted": True, "doc_id": doc_id}


# External Multi-Source Benchmark Sync Endpoints
@app.post("/api/benchmarks/sync")
async def sync_benchmarks_endpoint(request: Request):
    """Manually triggers multi-source benchmark ingestion enforcing a 60s cooldown."""
    _check_rate_limit(request)
    try:
        return await benchmarks_sync.sync_all_benchmarks_manual()
    except benchmarks_sync.SyncCooldownError as e:
        retry_int = math.ceil(e.retry_after_s)
        return Response(
            content=json.dumps({
                "detail": str(e),
                "retry_after": round(e.retry_after_s, 1),
            }),
            status_code=429,
            media_type="application/json",
            headers={"Retry-After": str(max(1, retry_int))},
        )
    except Exception as e:
        logger.error(f"Manual benchmark sync failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/benchmarks/sources")
async def get_benchmarks_sources_endpoint(request: Request):
    """Returns external benchmark feed statuses, counts, and quota info."""
    _check_rate_limit(request)
    try:
        return benchmarks_sync.get_sources_summary()
    except Exception as e:
        logger.error(f"Failed to get benchmark sources: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Mount Frontend / Static Files directory if it exists
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/frontend", StaticFiles(directory=STATIC_DIR), name="frontend")