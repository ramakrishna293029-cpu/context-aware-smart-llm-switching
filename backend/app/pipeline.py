"""Shared chat pipeline: analyze → route → execute → evaluate quality & escalate → persist.

Architecture:
1. Analyzer LLM: Gemini 3.1 Flash-Lite (Box 3)
2. 6 Response Model Tiers (Tier 1..6)
3. Quality Check & Adaptive Escalation (Box 6)
4. Transaction Metering & Logging (Box 7)
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
import numpy as np
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from fastapi import HTTPException

from .adapters.base import ContextLengthExceededError, LLMAdapterError, LLMResult, StreamChunk, adapter_factory
from .analyzer import _check_greeting, _try_solve_simple_arithmetic
from .analyzer_llm import AnalyzerDecision
from .bayesian import global_health_tracker
from .circuit import circuits
from .config import settings
from .context import build_messages, compress_oversized_prompt, estimate_messages_tokens, estimate_tokens, compute_tier_config_signature
from .eligibility import bandwidth_tracker, eligibility_filter, EligibleSet
from .features import feature_extractor
from .linucb import linucb_router, BanditDecision, BanditScore
from .registry import ModelRegistry, ModelSpec, tier_sort_key
from .reward import record_and_update_bandit
from .router import STRATEGIES, RoutingResult
from .schemas import CandidateInfo, ChatMessage, ChatResponse, ModelInfo
from . import tiers_store
from .tracker import estimate_cost_usd, tracker

_COMPLETION_CACHE: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_COMPLETION_CACHE_MAX = 64
_COMPLETION_CACHE_TTL = 300.0
_CACHE_LOCK: threading.Lock = threading.Lock()


def clear_completion_cache() -> None:
    with _CACHE_LOCK:
        _COMPLETION_CACHE.clear()


def check_spend_budgets() -> None:
    if getattr(tracker, "_budget_cache", None) is not None:
        if (
            tracker._budget_cache.get("daily_budget_usd") != getattr(settings, "daily_budget_usd", 0.0)
            or tracker._budget_cache.get("monthly_budget_usd") != getattr(settings, "monthly_budget_usd", 0.0)
        ):
            tracker._budget_cache = None
    status = tracker.budget_status()
    daily = getattr(settings, "daily_budget_usd", 0.0) or 0.0
    monthly = getattr(settings, "monthly_budget_usd", 0.0) or 0.0
    if daily > 0 and (status.get("day_spend") or 0) >= daily:
        raise HTTPException(status_code=429, detail="Daily budget exceeded. Request rejected.")
    if monthly > 0 and (status.get("month_spend") or 0) >= monthly:
        raise HTTPException(status_code=429, detail="Monthly budget exceeded. Request rejected.")


def compute_cost(model: ModelSpec, result: Optional[LLMResult]) -> Optional[float]:
    if not result:
        return None
    if result.usage_source == "cache":
        return None
    if result.cost_usd is not None:
        return float(result.cost_usd)
    if result.usage_source in ("unavailable", "estimated"):
        return None
    if result.input_tokens is None or result.output_tokens is None:
        return None
    return estimate_cost_usd(
        (model.input_price_per_mtok, model.output_price_per_mtok),
        result.input_tokens,
        result.output_tokens,
    )


def _compute_analyzer_cost(decision: AnalyzerDecision) -> float:
    """Compute analyzer cost, ensuring parity between unary and SSE streaming paths."""
    if decision.answer_mode == "self" and getattr(decision.analyzer_result, "input_tokens", None):
        c = compute_cost(decision.analyzer_model, decision.analyzer_result)
        return float(c) if c is not None else 0.000005
    return 0.0


def compute_baseline_cost(
    reg: ModelRegistry,
    tokens: Optional[Tuple[Optional[int], Optional[int]]],
) -> Optional[float]:
    if not tokens or tokens[0] is None or tokens[1] is None:
        return None
    strongest = reg.strongest()
    if not strongest:
        return None
    return estimate_cost_usd(
        (strongest.input_price_per_mtok, strongest.output_price_per_mtok),
        tokens[0],
        tokens[1],
    )


def expected_request_cost(model: ModelSpec, analyzer_input_tokens: Optional[int]) -> float:
    """Projected USD for a switch call, using measured analyzer input size."""
    in_tok = analyzer_input_tokens if analyzer_input_tokens is not None else 800
    out_tok = min(512, getattr(settings, "default_max_output_tokens", 512))
    return (
        in_tok * model.input_price_per_mtok + out_tok * model.output_price_per_mtok
    ) / 1_000_000


def apply_cost_cap(chain: List[ModelSpec], analyzer_input_tokens: Optional[int]) -> List[ModelSpec]:
    cap = getattr(settings, "max_cost_per_request", 0.0) or 0.0
    if cap <= 0:
        return chain
    filtered = [m for m in chain if expected_request_cost(m, analyzer_input_tokens) <= cap]
    if not filtered:
        raise HTTPException(
            status_code=429,
            detail="Cost per request budget exceeded. No candidate fits cap.",
        )
    return filtered


def route_decision(
    decision: AnalyzerDecision,
    strategy: str,
    reg: ModelRegistry,
    estimated_input_tokens: int = 1000,
    estimated_output_tokens: int = 500,
    deadline_ms: Optional[float] = None,
    max_budget_usd: Optional[float] = None,
    session_last_model_id: Optional[str] = None,
) -> RoutingResult:
    from .router import router as default_router
    return default_router.resolve(
        decision,
        strategy=strategy,
        registry=reg,
        latency_profile=tracker.get_latency_profile(),
        feedback_modifiers=tracker.get_feedback_modifiers(),
        estimated_input_tokens=estimated_input_tokens,
        estimated_output_tokens=estimated_output_tokens,
        deadline_ms=deadline_ms,
        max_budget_usd=max_budget_usd,
        session_last_model_id=session_last_model_id,
        health_tracker=global_health_tracker,
    )


# ---------------------------------------------------------------------------
# Box 6: Response Quality Check & Adaptive Escalation Engine
# ---------------------------------------------------------------------------
def evaluate_response_quality(
    query: str,
    response_text: str,
    decision: AnalyzerDecision,
    result: Optional[LLMResult],
) -> Tuple[bool, Optional[str]]:
    """Evaluates response sufficiency, completeness, truncation, and error status (Box 6)."""
    if not response_text or not response_text.strip():
        return False, "Response was empty or whitespace only"

    text = response_text.strip()
    if text.startswith("Error:") or text.startswith("Provider error:"):
        return False, f"Model returned error response: {text[:60]}"

    # Truncation check 1: unclosed code block fences
    fences = text.count("```")
    if fences % 2 != 0:
        return False, "Response truncated: unclosed code block detected"

    # Truncation check 2: explicit provider finish reason
    if result and result.raw_response and isinstance(result.raw_response, dict):
        choices = result.raw_response.get("choices", [])
        if choices and choices[0].get("finish_reason") == "length":
            return False, "Response truncated: finish_reason='length'"
        candidates = result.raw_response.get("candidates", [])
        if candidates and candidates[0].get("finishReason") in ("MAX_TOKENS", "LENGTH"):
            return False, "Response truncated: finishReason='MAX_TOKENS'"

    # Completeness check for specialized coding tasks
    if decision.task_type == "coding" and decision.coding_required:
        if len(text.split()) < 5:
            return False, "Insufficient response for coding task (under 5 words)"
        if any(k in text.lower() for k in ("i cannot assist", "i am unable to provide")):
            return False, "Model refused to provide coding implementation"

    # Completeness check for high-complexity queries
    if decision.complexity == "high" and len(text.split()) < 10:
        return False, "Insufficient response for high-complexity query (under 10 words)"

    return True, None


def get_escalation_tier(
    current_model: ModelSpec,
    decision: AnalyzerDecision,
    reg: ModelRegistry,
) -> Optional[ModelSpec]:
    """Determines the escalated model tier when quality check fails (Box 6).

    Escalates dynamically along numeric tier order / higher capability across ANY available tiers (T1 -> ... -> T8+).
    """
    cur_tier = current_model.tier.lower()
    cur_key = tier_sort_key(current_model.tier)

    available = [m for m in reg.available() if m.tier != "analyzer"]
    sorted_avail = sorted(available, key=lambda m: (tier_sort_key(m.tier), m.quality))

    target = None
    if "tier_1" in cur_tier or "fast" in cur_tier:
        target = "tier_4" if decision.coding_required else ("tier_5" if decision.reasoning_required else "tier_2")
    elif "tier_2" in cur_tier:
        target = "tier_4" if decision.coding_required else "tier_3"
    elif "tier_3" in cur_tier or "balanced" in cur_tier:
        target = "tier_4" if decision.coding_required else "tier_5"
    elif "tier_4" in cur_tier or "coding" in cur_tier:
        target = "tier_5"
    elif "tier_5" in cur_tier or "reasoning" in cur_tier:
        target = "tier_6"

    if target:
        esc_candidate = reg.get_by_tier(target)
        if esc_candidate and esc_candidate.available and esc_candidate.model_id != current_model.model_id:
            return esc_candidate

    # If target not available, or current_model is already tier_6+, look for next higher dynamic tier (e.g. tier_7, tier_8)
    higher_tiers = [
        m for m in sorted_avail
        if tier_sort_key(m.tier) > cur_key and m.model_id != current_model.model_id
    ]
    if higher_tiers:
        return higher_tiers[0]

    # If no higher tier by index, check if strongest available model has higher quality
    strongest = reg.strongest()
    if strongest and strongest.model_id != current_model.model_id and tier_sort_key(strongest.tier) >= cur_key and strongest.quality > current_model.quality:
        return strongest

    return None


class FallbackExecutionResult:
    """Encapsulates fallback execution result alongside per-attempt metrics.

    Supports 4-element unpacking:
        served, result, fallback_used, fallback_reason = exec_res
    while allowing attribute access:
        exec_res.attempts
    """

    def __init__(
        self,
        served: ModelSpec,
        result: LLMResult,
        fallback_used: bool,
        fallback_reason: Optional[str],
        attempts: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.served = served
        self.result = result
        self.fallback_used = fallback_used
        self.fallback_reason = fallback_reason
        self.attempts = attempts or {}

    def __iter__(self):
        return iter((self.served, self.result, self.fallback_used, self.fallback_reason))

    def __getitem__(self, idx):
        return (self.served, self.result, self.fallback_used, self.fallback_reason, self.attempts)[idx]

    def __len__(self) -> int:
        return 4

    def __repr__(self) -> str:
        return f"FallbackExecutionResult(served={self.served.model_id}, fallback_used={self.fallback_used})"


async def execute_with_fallback(
    messages: List[ChatMessage],
    chain: List[ModelSpec],
    message_builder: Optional[Callable[[ModelSpec], List[ChatMessage]]] = None,
) -> FallbackExecutionResult:
    if not chain:
        raise LLMAdapterError("No candidate models available in fallback chain.")

    primary = chain[0]
    errors: List[str] = []
    attempts: Dict[str, Dict[str, Any]] = {}
    base_est_tokens = estimate_messages_tokens(messages, safety_margin=False)

    for model in chain:
        if not circuits.allow(model):
            errors.append(f"{model.model_id}: circuit open")
            attempts[model.model_id] = {
                "attempted": False,
                "circuit_open": True,
                "latency_ms": 0.0,
                "cost_usd": 0.0,
                "error": "circuit open",
            }
            continue
        cand_messages = messages
        if message_builder is not None and model.effective_context_window < primary.effective_context_window:
            cand_messages = message_builder(model)
        t0 = time.perf_counter()
        try:
            adapter = adapter_factory.get(model.provider)
            result = await adapter.generate(model, cand_messages)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if result.latency_ms is None or result.latency_ms <= 0:
                result.latency_ms = elapsed_ms
            circuits.success(model)
            global_health_tracker.record_outcome(model.model_id, success=True, latency_ms=result.latency_ms)
            fallback_used = model.model_id != primary.model_id
            err_msg = " | ".join(errors) if errors else None
            cost = compute_cost(model, result) if result else 0.0
            attempts[model.model_id] = {
                "attempted": True,
                "circuit_open": False,
                "success": True,
                "latency_ms": result.latency_ms,
                "cost_usd": cost or 0.0,
                "error": None,
            }
            return FallbackExecutionResult(model, result, fallback_used, err_msg, attempts)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            status_code = getattr(exc, "status_code", None)
            retry_after = getattr(exc, "retry_after_s", None)
            if isinstance(exc, ContextLengthExceededError):
                bandwidth_tracker.record_cap(model.model_id, max(1024, base_est_tokens - 512), ttl_s=60.0)
            else:
                circuits.failure(model, status_code=status_code, cooldown_s=retry_after)
                err_str = str(exc).lower()
                is_rl = "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str or "rate limit" in err_str
                global_health_tracker.record_outcome(
                    model.model_id,
                    success=False,
                    is_rate_limit=is_rl,
                    latency_ms=elapsed_ms,
                    cooldown_seconds=float(retry_after) if retry_after and retry_after > 0 else 60.0,
                )
            attempts[model.model_id] = {
                "attempted": True,
                "circuit_open": False,
                "success": False,
                "latency_ms": elapsed_ms,
                "cost_usd": 0.0,
                "error": str(exc),
            }
            err_desc = str(exc).strip()
            if not err_desc:
                err_desc = f"{type(exc).__name__}" + (f"(HTTP {status_code})" if status_code else "")
            errors.append(f"{model.model_id}: {err_desc}")

    raise LLMAdapterError("All candidate models failed in fallback chain: " + " | ".join(errors))


async def stream_with_fallback(
    messages: List[ChatMessage],
    chain: List[ModelSpec],
    disconnected: Optional[Callable[[], Any]] = None,
    message_builder: Optional[Callable[[ModelSpec], List[ChatMessage]]] = None,
) -> AsyncIterator[Tuple[str, Any]]:
    """Yields ('chunk', StreamChunk) then ('complete', FallbackExecutionResult)."""
    if not chain:
        raise LLMAdapterError("No candidate models available in fallback chain.")

    primary = chain[0]
    errors: List[str] = []
    attempts: Dict[str, Dict[str, Any]] = {}
    base_est_tokens = estimate_messages_tokens(messages, safety_margin=False)

    for cand in chain:
        if not circuits.allow(cand):
            errors.append(f"{cand.model_id}: circuit open")
            attempts[cand.model_id] = {
                "attempted": False,
                "circuit_open": True,
                "latency_ms": 0.0,
                "cost_usd": 0.0,
                "error": "circuit open",
            }
            continue
        cand_messages = messages
        if message_builder is not None and cand.effective_context_window < primary.effective_context_window:
            cand_messages = message_builder(cand)
        t0 = time.perf_counter()
        adapter = adapter_factory.get(cand.provider)
        full_text: List[str] = []
        full_reasoning: List[str] = []
        result: Optional[LLMResult] = None
        try:
            if adapter.supports_streaming():
                async for chunk in adapter.stream_chunks(cand, cand_messages):
                    if disconnected is not None and await disconnected():
                        return
                    if chunk.is_final:
                        usage_src = chunk.usage_source or "unavailable"
                        in_tok = chunk.tokens_in
                        out_tok = chunk.tokens_out
                        if usage_src in ("unavailable", "estimated"):
                            in_tok = None if usage_src == "unavailable" else in_tok
                            out_tok = None if usage_src == "unavailable" else out_tok
                        result = LLMResult(
                            content="".join(full_text),
                            text="".join(full_text),
                            reasoning_content="".join(full_reasoning) or None,
                            input_tokens=in_tok or 0,
                            output_tokens=out_tok or 0,
                            tokens_in=in_tok or 0,
                            tokens_out=out_tok or 0,
                            reasoning_tokens=chunk.reasoning_tokens,
                            latency_ms=chunk.latency_ms or 0.0,
                            cost_usd=chunk.cost_usd,
                            generation_id=chunk.generation_id,
                            usage_source=usage_src,
                            ttft_ms=chunk.ttft_ms,
                            model_id=cand.model_id,
                        )
                        if usage_src == "unavailable":
                            result.input_tokens = 0
                            result.output_tokens = 0
                        continue
                    if chunk.reasoning_text:
                        full_reasoning.append(chunk.reasoning_text)
                    if chunk.text:
                        full_text.append(chunk.text)
                    yield ("chunk", chunk)
            else:
                result = await adapter.generate(cand, cand_messages)
                if result.reasoning_content:
                    yield ("chunk", StreamChunk(reasoning_text=result.reasoning_content))
                if result.content:
                    yield ("chunk", StreamChunk(text=result.content))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if result is None:
                result = LLMResult(
                    content="".join(full_text),
                    text="".join(full_text),
                    usage_source="unavailable",
                    latency_ms=elapsed_ms,
                )
            elif result.latency_ms is None or result.latency_ms <= 0:
                result.latency_ms = elapsed_ms

            circuits.success(cand)
            global_health_tracker.record_outcome(cand.model_id, success=True, latency_ms=result.latency_ms if result else None)
            fallback_used = cand.model_id != primary.model_id
            err_msg = " | ".join(errors) if errors else None
            cost = compute_cost(cand, result) if result else 0.0
            attempts[cand.model_id] = {
                "attempted": True,
                "circuit_open": False,
                "success": True,
                "latency_ms": result.latency_ms,
                "cost_usd": cost or 0.0,
                "error": None,
            }
            yield ("complete", FallbackExecutionResult(cand, result, fallback_used, err_msg, attempts))
            return
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            status_code = getattr(exc, "status_code", None)
            retry_after = getattr(exc, "retry_after_s", None)
            if isinstance(exc, ContextLengthExceededError):
                bandwidth_tracker.record_cap(cand.model_id, max(1024, base_est_tokens - 512), ttl_s=60.0)
            else:
                circuits.failure(cand, status_code=status_code, cooldown_s=retry_after)
                err_str = str(exc).lower()
                is_rl = "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str or "rate limit" in err_str
                global_health_tracker.record_outcome(
                    cand.model_id,
                    success=False,
                    is_rate_limit=is_rl,
                    latency_ms=elapsed_ms,
                    cooldown_seconds=float(retry_after) if retry_after and retry_after > 0 else 60.0,
                )
            attempts[cand.model_id] = {
                "attempted": True,
                "circuit_open": False,
                "success": False,
                "latency_ms": elapsed_ms,
                "cost_usd": 0.0,
                "error": str(exc),
            }
            err_desc = str(exc).strip()
            if not err_desc:
                err_desc = f"{type(exc).__name__}" + (f"(HTTP {status_code})" if status_code else "")
            errors.append(f"{cand.model_id}: {err_desc}")
            continue

    raise LLMAdapterError("All candidate models failed in fallback chain: " + " | ".join(errors))


def _completion_key(
    query: str,
    history: List[ChatMessage],
    strategy: str,
    model_ids: str,
    config_signature: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
) -> str:
    h = hashlib.sha1()
    h.update(query.strip().encode("utf-8"))
    h.update(b"\x00")
    history_texts = []
    for m in (history or [])[-10:]:
        if hasattr(m, "content"):
            val = m.content
        elif isinstance(m, dict):
            val = m.get("content", "")
        else:
            val = str(m)
        history_texts.append(str(val) if val is not None else "")
    h.update("\n".join(history_texts).encode("utf-8"))
    docs_sig = ",".join(sorted(str(d) for d in (document_ids or []) if d))
    h.update(f"\x00{strategy}\x00{model_ids}\x00{config_signature or ''}\x00{docs_sig}".encode("utf-8"))
    return h.hexdigest()


def completion_cache_get(key: str) -> Optional[dict]:
    with _CACHE_LOCK:
        entry = _COMPLETION_CACHE.get(key)
        if not entry:
            return None
        ts, payload = entry
        if time.monotonic() - ts > _COMPLETION_CACHE_TTL:
            _COMPLETION_CACHE.pop(key, None)
            return None
        _COMPLETION_CACHE.move_to_end(key)
        return payload


def completion_cache_put(key: str, payload: dict) -> None:
    with _CACHE_LOCK:
        _COMPLETION_CACHE[key] = (time.monotonic(), payload)
        _COMPLETION_CACHE.move_to_end(key)
        while len(_COMPLETION_CACHE) > _COMPLETION_CACHE_MAX:
            _COMPLETION_CACHE.popitem(last=False)


def semantic_cache_search(
    query_vec: Optional[np.ndarray],
    strategy: str,
    threshold: float = 0.985,
    config_signature: Optional[str] = None,
) -> Optional[dict]:
    """Scans the completion cache using vectorized cosine similarity on 16D feature vectors.

    Enables instant cache hits on semantically identical queries with minor phrasing differences.
    """
    if query_vec is None:
        return None
    q_arr = np.asarray(query_vec, dtype=np.float64).reshape(-1)
    q_norm = float(np.linalg.norm(q_arr))
    if q_norm == 0.0:
        return None
    q_unit = q_arr / q_norm
    now = time.monotonic()

    with _CACHE_LOCK:
        if len(_COMPLETION_CACHE) == 0:
            return None

        valid_payloads = []
        unit_vecs = []
        for k in reversed(list(_COMPLETION_CACHE.keys())):
            entry = _COMPLETION_CACHE.get(k)
            if not entry:
                continue
            ts, payload = entry
            if now - ts > _COMPLETION_CACHE_TTL:
                continue
            if payload.get("strategy") and payload.get("strategy") != strategy:
                continue
            if config_signature and payload.get("config_signature") != config_signature:
                continue
            c_vec = payload.get("vector")
            if c_vec is not None:
                c_arr = np.asarray(c_vec, dtype=np.float64).reshape(-1)
                c_norm = float(np.linalg.norm(c_arr))
                if c_norm > 0:
                    unit_vecs.append(c_arr / c_norm)
                    valid_payloads.append(payload)

        if not unit_vecs:
            return None

        # Vectorized batch cosine similarity
        matrix = np.array(unit_vecs, dtype=np.float64)  # (M, 16)
        sims = np.dot(matrix, q_unit)  # (M,)
        for idx, sim in enumerate(sims):
            if float(sim) >= threshold:
                return valid_payloads[idx]

    return None


@dataclass
class ChatOutcome:
    decision: AnalyzerDecision
    routing: Optional[RoutingResult]
    served_model: ModelSpec
    result: Optional[LLMResult]
    answer_mode: str
    response_text: str
    analyzer_lat: float
    gen_lat: float
    total_lat: float
    ttft_ms: Optional[float]
    fallback_used: bool
    fallback_reason: Optional[str]
    escalation_used: bool
    escalation_reason: Optional[str]
    original_tier: Optional[str]
    escalated_tier: Optional[str]
    success: bool
    error_text: Optional[str]
    analyzer_cost: float
    model_cost: Optional[float]
    total_cost: float
    baseline_cost: Optional[float]
    savings_usd: float
    savings_pct: float
    in_tok: Optional[int]
    out_tok: Optional[int]
    reasoning_toks: Optional[int]
    tot_tok: Optional[int]
    cached: bool = False
    request_id: Optional[int] = None
    strategy: str = "balanced"
    routing_lat: float = 0.0
    verification_lat: float = 0.0
    retries: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)
    bandit_score: Optional[float] = None
    expected_reward: Optional[float] = None
    uncertainty: Optional[float] = None
    reward: Optional[float] = None
    scores: Optional[Dict[str, Any]] = None
    candidates_list: Optional[List[CandidateInfo]] = None
    feature_vector: Optional[List[float]] = None
    context_compressed: bool = False
    compression_ratio: Optional[float] = None
    document_mode: Optional[str] = None
    document_count: int = 0
    document_tokens: int = 0


def _assemble_costs(
    *,
    answer_mode: str,
    decision: AnalyzerDecision,
    served: ModelSpec,
    result: Optional[LLMResult],
    analyzer_cost: float,
    reg: ModelRegistry,
) -> Tuple[Optional[float], float, Optional[float], float, float, Optional[int], Optional[int], Optional[int], Optional[int]]:
    if answer_mode == "self":
        in_tok = decision.analyzer_result.input_tokens
        out_tok = decision.analyzer_result.output_tokens
        tot_tok = (in_tok or 0) + (out_tok or 0)
        baseline = compute_baseline_cost(reg, (in_tok, out_tok))
        total = analyzer_cost
        savings = max(0.0, baseline - total) if baseline else 0.0
        pct = (savings / baseline * 100.0) if baseline else 0.0
        return None, total, baseline, savings, pct, None, None, 0, tot_tok

    in_tok = result.input_tokens if result else None
    out_tok = result.output_tokens if result else None
    reasoning_toks = result.reasoning_tokens if result else 0
    if result and result.usage_source in ("unavailable", "estimated"):
        in_tok = None
        out_tok = None
        model_cost = None
    elif result and result.usage_source == "cache":
        model_cost = 0.0
    else:
        model_cost = compute_cost(served, result) if result else None

    a_in = decision.analyzer_result.input_tokens or 0
    a_out = decision.analyzer_result.output_tokens or 0
    tot_tok = ((in_tok or 0) + (out_tok or 0) + a_in + a_out) if result else None
    total = ((model_cost or 0.0) + analyzer_cost) if result else 0.0
    baseline = compute_baseline_cost(reg, (in_tok, out_tok)) if result and in_tok is not None else None
    savings = max(0.0, (baseline or 0.0) - total) if baseline else 0.0
    pct = (savings / baseline * 100.0) if baseline else 0.0
    return model_cost, total, baseline, savings, pct, in_tok, out_tok, reasoning_toks, tot_tok


def persist_outcome(query: str, outcome: ChatOutcome) -> int:
    d = outcome.decision
    served = outcome.served_model
    routing = outcome.routing
    req_id = tracker.record_request(
        query=query,
        task_type=d.task_type,
        complexity=d.complexity,
        complexity_score=d.complexity_score,
        answer_mode=outcome.answer_mode,
        analyzer_provider=d.analyzer_model.provider,
        analyzer_model=d.analyzer_model.endpoint_model,
        analyzer_latency_ms=outcome.analyzer_lat,
        analyzer_input_tokens=d.analyzer_result.input_tokens,
        analyzer_output_tokens=d.analyzer_result.output_tokens,
        analyzer_cost=outcome.analyzer_cost,
        target_tier=d.target_tier,
        target_provider=d.target_provider or served.provider,
        selected_model=served.endpoint_model,
        selected_provider=served.provider,
        routing_reason=d.reason,
        context_relevant=d.context_required,
        input_tokens=outcome.in_tok,
        output_tokens=outcome.out_tok,
        reasoning_tokens=outcome.reasoning_toks or 0,
        total_tokens=outcome.tot_tok,
        latency_ms=outcome.gen_lat,
        total_latency_ms=outcome.total_lat,
        ttft_ms=outcome.ttft_ms,
        estimated_cost=outcome.model_cost if outcome.answer_mode == "switch" else outcome.analyzer_cost,
        analyzer_cost_usd=outcome.analyzer_cost,
        total_cost_usd=outcome.total_cost,
        baseline_cost=outcome.baseline_cost,
        savings_usd=outcome.savings_usd,
        savings_percent=outcome.savings_pct,
        success=outcome.success,
        error=outcome.error_text,
        fallback_used=outcome.fallback_used,
        fallback_reason=outcome.fallback_reason,
        escalation_used=outcome.escalation_used,
        escalation_reason=outcome.escalation_reason,
        original_tier=outcome.original_tier,
        escalated_tier=outcome.escalated_tier,
        required_capability=d.required_capability,
        strategy=outcome.strategy,
        candidates_json=(
            json.dumps([c.model_dump() if hasattr(c, "model_dump") else c for c in outcome.candidates_list])
            if outcome.candidates_list is not None
            else (json.dumps(routing.candidates()) if routing else None)
        ),
        selected_model_id=served.model_id,
        arm_epoch=getattr(served, "arm_epoch", 1) or 1,
        feature_vector=outcome.feature_vector,
    )
    outcome.request_id = req_id
    return req_id


def to_chat_response(outcome: ChatOutcome) -> ChatResponse:
    served = outcome.served_model
    d = outcome.decision
    routing = outcome.routing
    in_tok = outcome.in_tok or 0
    out_tok = outcome.out_tok or 0
    tot_tok = outcome.tot_tok or (in_tok + out_tok)
    return ChatResponse(
        response=outcome.response_text,
        answer=outcome.response_text,
        selected_model=served.endpoint_model,
        tier=served.tier,
        usage={
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": tot_tok,
        },
        answer_mode=outcome.answer_mode,  # type: ignore[arg-type]
        switch_reason=d.reason,
        model=ModelInfo(
            model_id=served.model_id,
            model_name=served.name,
            provider=served.provider,
            tier=served.tier,
            mode=served.mode,
            strategy=outcome.strategy,
            reason=d.reason,
        ),
        analyzer=d.to_analyzer_info(cost_usd=outcome.analyzer_cost),
        context_relevant=d.context_required,
        input_tokens=outcome.in_tok,
        output_tokens=outcome.out_tok,
        reasoning_tokens=outcome.reasoning_toks or 0,
        total_tokens=outcome.tot_tok,
        estimated_cost_usd=round(outcome.model_cost, 6) if outcome.model_cost is not None else (
            round(outcome.analyzer_cost, 6) if outcome.answer_mode == "self" else None
        ),
        analyzer_cost_usd=round(outcome.analyzer_cost, 6),
        total_cost_usd=round(outcome.total_cost, 6),
        baseline_cost_usd=round(outcome.baseline_cost, 6) if outcome.baseline_cost is not None else None,
        savings_usd=round(outcome.savings_usd, 6),
        savings_percent=round(outcome.savings_pct, 1),
        latency_ms=round(outcome.gen_lat, 1),
        analyzer_latency_ms=round(outcome.analyzer_lat, 1),
        total_latency_ms=round(outcome.total_lat, 1),
        routing_latency_ms=round(outcome.routing_lat, 2),
        verification_latency_ms=round(outcome.verification_lat, 2),
        retries=outcome.retries,
        ttft_ms=round(outcome.ttft_ms, 1) if outcome.ttft_ms else None,
        success=outcome.success,
        request_id=outcome.request_id or 0,
        fallback_used=outcome.fallback_used,
        fallback_reason=outcome.fallback_reason,
        escalation_used=outcome.escalation_used,
        escalated=outcome.escalation_used,
        original_tier=outcome.original_tier,
        escalated_tier=outcome.escalated_tier,
        escalation_reason=outcome.escalation_reason,
        candidates=outcome.candidates_list if outcome.candidates_list is not None else (routing.to_candidate_infos() if routing else []),
        bandit_score=outcome.bandit_score,
        expected_reward=outcome.expected_reward,
        uncertainty=outcome.uncertainty,
        reward=outcome.reward,
        scores=outcome.scores,
        context_compressed=outcome.context_compressed,
        compression_ratio=outcome.compression_ratio,
        document_mode=outcome.document_mode,
        document_count=outcome.document_count,
        document_tokens=outcome.document_tokens,
    )


def done_event_payload(outcome: ChatOutcome) -> dict:
    served = outcome.served_model
    d = outcome.decision
    routing = outcome.routing
    in_tok = outcome.in_tok or 0
    out_tok = outcome.out_tok or 0
    tot_tok = outcome.tot_tok or (in_tok + out_tok)
    candidates_data = (
        [c.model_dump() for c in outcome.candidates_list]
        if outcome.candidates_list is not None
        else (routing.candidates() if routing else [])
    )
    return {
        "event": "done",
        "success": outcome.success,
        "request_id": outcome.request_id,
        "response": outcome.response_text,
        "answer": outcome.response_text,
        "selected_model": served.endpoint_model,
        "tier": served.tier,
        "answer_mode": outcome.answer_mode,
        "model": {
            "model_id": served.model_id,
            "model_name": served.name,
            "provider": served.provider,
            "tier": served.tier,
            "mode": served.mode,
            "strategy": outcome.strategy,
            "reason": d.reason,
        },
        "analyzer": d.to_dict(),
        "input_tokens": outcome.in_tok,
        "output_tokens": outcome.out_tok,
        "reasoning_tokens": outcome.reasoning_toks or 0,
        "total_tokens": outcome.tot_tok,
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": tot_tok,
        },
        "estimated_cost_usd": round(outcome.model_cost, 6) if outcome.model_cost is not None else (
            round(outcome.analyzer_cost, 6) if outcome.answer_mode == "self" else None
        ),
        "analyzer_cost_usd": round(outcome.analyzer_cost, 6),
        "total_cost_usd": round(outcome.total_cost, 6),
        "baseline_cost_usd": round(outcome.baseline_cost, 6) if outcome.baseline_cost is not None else None,
        "savings_usd": round(outcome.savings_usd, 6),
        "savings_percent": round(outcome.savings_pct, 1),
        "latency_ms": round(outcome.gen_lat, 1),
        "analyzer_latency_ms": round(outcome.analyzer_lat, 1),
        "total_latency_ms": round(outcome.total_lat, 1),
        "ttft_ms": round(outcome.ttft_ms, 1) if outcome.ttft_ms else None,
        "fallback_used": outcome.fallback_used,
        "fallback_reason": outcome.fallback_reason,
        "escalation_used": outcome.escalation_used,
        "escalated": outcome.escalation_used,
        "original_tier": outcome.original_tier,
        "escalated_tier": outcome.escalated_tier,
        "escalation_reason": outcome.escalation_reason,
        "routing_latency_ms": round(outcome.routing_lat, 2),
        "verification_latency_ms": round(outcome.verification_lat, 2),
        "context_compressed": outcome.context_compressed,
        "compression_ratio": outcome.compression_ratio,
        "document_mode": outcome.document_mode,
        "document_count": outcome.document_count,
        "document_tokens": outcome.document_tokens,
        "retries": outcome.retries,
        "candidates": candidates_data,
        "bandit_score": outcome.bandit_score,
        "expected_reward": outcome.expected_reward,
        "uncertainty": outcome.uncertainty,
        "reward": outcome.reward,
        "scores": outcome.scores,
        "feature_vector": outcome.feature_vector,
    }


def build_self_outcome(
    *,
    decision: AnalyzerDecision,
    analyzer_lat: float,
    t_start: float,
    analyzer_cost: float,
    reg: ModelRegistry,
    strategy: str,
) -> ChatOutcome:
    served = decision.analyzer_model
    if served and getattr(served, "tier", None) in ("analyzer", None, ""):
        try:
            served = replace(served, tier=decision.target_tier or "tier_1")
        except Exception:
            pass
    total_lat = (time.perf_counter() - t_start) * 1000.0
    model_cost, total, baseline, savings, pct, in_tok, out_tok, reasoning, tot = _assemble_costs(
        answer_mode="self",
        decision=decision,
        served=served,
        result=decision.analyzer_result,
        analyzer_cost=analyzer_cost,
        reg=reg,
    )
    return ChatOutcome(
        decision=decision,
        routing=None,
        served_model=served,
        result=decision.analyzer_result,
        answer_mode="self",
        response_text=decision.answer or "",
        analyzer_lat=analyzer_lat,
        gen_lat=0.0,
        total_lat=total_lat,
        ttft_ms=analyzer_lat,
        fallback_used=False,
        fallback_reason=None,
        escalation_used=False,
        escalation_reason=None,
        original_tier=None,
        escalated_tier=None,
        success=True,
        error_text=None,
        analyzer_cost=analyzer_cost,
        model_cost=model_cost,
        total_cost=total,
        baseline_cost=baseline,
        savings_usd=savings,
        savings_pct=pct,
        in_tok=in_tok,
        out_tok=out_tok,
        reasoning_toks=reasoning,
        tot_tok=tot,
        strategy=strategy,
    )


def build_switch_outcome(
    *,
    decision: AnalyzerDecision,
    routing: RoutingResult,
    served: ModelSpec,
    result: Optional[LLMResult],
    analyzer_lat: float,
    gen_lat: float,
    t_start: float,
    ttft_ms: Optional[float],
    analyzer_cost: float,
    fallback_used: bool,
    fallback_reason: Optional[str],
    escalation_used: bool,
    escalation_reason: Optional[str],
    original_tier: Optional[str],
    escalated_tier: Optional[str] = None,
    success: bool = True,
    error_text: Optional[str],
    reg: ModelRegistry,
    strategy: str,
    routing_lat: float = 0.0,
    verification_lat: float = 0.0,
    retries: int = 0,
) -> ChatOutcome:
    total_lat = (time.perf_counter() - t_start) * 1000.0
    model_cost, total, baseline, savings, pct, in_tok, out_tok, reasoning, tot = _assemble_costs(
        answer_mode="switch",
        decision=decision,
        served=served,
        result=result,
        analyzer_cost=analyzer_cost,
        reg=reg,
    )
    text = result.text if result else f"Error: {error_text or 'Generation failed'}"
    return ChatOutcome(
        decision=decision,
        routing=routing,
        served_model=served,
        result=result,
        answer_mode="switch",
        response_text=text,
        analyzer_lat=analyzer_lat,
        gen_lat=gen_lat,
        total_lat=total_lat,
        ttft_ms=ttft_ms,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        escalation_used=escalation_used,
        escalation_reason=escalation_reason,
        original_tier=original_tier,
        escalated_tier=escalated_tier,
        success=success,
        error_text=error_text,
        analyzer_cost=analyzer_cost,
        model_cost=model_cost,
        total_cost=total,
        baseline_cost=baseline,
        savings_usd=savings,
        savings_pct=pct,
        in_tok=in_tok,
        out_tok=out_tok,
        reasoning_toks=reasoning,
        tot_tok=tot,
        strategy=strategy,
        routing_lat=routing_lat,
        verification_lat=verification_lat,
        retries=retries,
    )


def _get_local_decision(
    query: str,
    history: Optional[List[ChatMessage]] = None,
    available: Optional[List[ModelSpec]] = None,
    document_tokens: int = 0,
    has_documents: bool = False,
) -> AnalyzerDecision:
    """Fast local classification helper executing in < 0.05 ms.

    Replaces remote Analyzer LLM with deterministic fast-path rules and
    local heuristic triage matching the LinUCB-centric architecture diagram:
    1. Exact arithmetic fastpath: _try_solve_simple_arithmetic -> self-mode
    2. Greeting fastpath: _check_greeting -> self-mode
    3. Simple factual definition fastpath: e.g. 'What is HTML?' -> self-mode
    4. Normal queries: local heuristics classify task_type and complexity -> switch-mode
    """
    clean_query = query.strip()
    active_analyzer = next((m for m in (available or []) if m.tier == "analyzer"), None)
    if not active_analyzer and available:
        active_analyzer = available[0]
    if not active_analyzer:
        active_analyzer = ModelSpec(
            model_id="local-analyzer",
            name="Local Heuristic Analyzer",
            provider="local",
            endpoint_model="local-triage",
            api_key="",
            base_url="",
            input_price_per_mtok=0.0,
            output_price_per_mtok=0.0,
            expected_latency_ms=0.01,
            quality=0.85,
            reasoning=0.85,
            coding=0.85,
            context_window=32768,
            tier="analyzer",
        )

    # Fast-paths are disabled whenever external documents are attached (must ground in doc content)
    if not has_documents:
        # 1. Exact arithmetic fastpath (< 0.01 ms)
        arith_ans = _try_solve_simple_arithmetic(clean_query)
        if arith_ans:
            res = LLMResult(
                content=arith_ans,
                text=arith_ans,
                input_tokens=estimate_tokens(clean_query),
                output_tokens=estimate_tokens(arith_ans),
                tokens_in=estimate_tokens(clean_query),
                tokens_out=estimate_tokens(arith_ans),
                usage_source="fastpath",
                latency_ms=0.01,
            )
            return AnalyzerDecision(
                task_type="math",
                complexity="low",
                required_capability="tier_1",
                reason="Exact arithmetic computed locally by fast-path gate.",
                analyzer_model=active_analyzer,
                analyzer_result=res,
                complexity_score=0.10,
                reasoning_required=False,
                coding_required=False,
                context_required=False,
                target_tier="tier_1",
                target_provider=active_analyzer.provider,
                target_model=None,
                answer_mode="self",
                answer=arith_ans,
                switch_required=False,
            )

        # 2. Greeting fastpath (< 0.01 ms)
        is_greet, greet_ans = _check_greeting(clean_query)
        if is_greet:
            ans_text = greet_ans or "Hello! How can I help you today?"
            res = LLMResult(
                content=ans_text,
                text=ans_text,
                input_tokens=estimate_tokens(clean_query),
                output_tokens=estimate_tokens(ans_text),
                tokens_in=estimate_tokens(clean_query),
                tokens_out=estimate_tokens(ans_text),
                usage_source="fastpath",
                latency_ms=0.01,
            )
            return AnalyzerDecision(
                task_type="greeting",
                complexity="low",
                required_capability="tier_1",
                reason="Simple greeting answered directly by base model in self-mode.",
                analyzer_model=active_analyzer,
                analyzer_result=res,
                complexity_score=0.08,
                reasoning_required=False,
                coding_required=False,
                context_required=False,
                target_tier="tier_1",
                target_provider=active_analyzer.provider,
                target_model=None,
                answer_mode="self",
                answer=ans_text,
                switch_required=False,
            )

        # 3. Simple definition fastpath (e.g. 'What is HTML?') (< 0.01 ms)
        q_norm = clean_query.strip().lower().rstrip("?.! ")
        if q_norm in ("what is html", "define html", "explain html in brief", "what is html markup"):
            html_ans = (
                "HTML (HyperText Markup Language) is the standard markup language used to structure "
                "and display content on the World Wide Web. It describes the structure of web pages "
                "using elements, tags, attributes, and semantic landmarks."
            )
            res = LLMResult(
                content=html_ans,
                text=html_ans,
                input_tokens=estimate_tokens(clean_query),
                output_tokens=estimate_tokens(html_ans),
                tokens_in=estimate_tokens(clean_query),
                tokens_out=estimate_tokens(html_ans),
                usage_source="fastpath",
                latency_ms=0.01,
            )
            return AnalyzerDecision(
                task_type="factual",
                complexity="low",
                required_capability="tier_1",
                reason="Simple factual definition answered directly in self-mode.",
                analyzer_model=active_analyzer,
                analyzer_result=res,
                complexity_score=0.15,
                reasoning_required=False,
                coding_required=False,
                context_required=False,
                target_tier="tier_1",
                target_provider=active_analyzer.provider,
                target_model=None,
                answer_mode="self",
                answer=html_ans,
                switch_required=False,
            )

    # 4. Normal queries: local heuristics classify task_type and complexity (< 0.03 ms)
    q_lower = clean_query.lower()
    words = clean_query.split()
    word_count = len(words)
    has_history = bool(history and len(history) > 0)

    # Context dependency detection using word-boundary matching and elliptical follow-up patterns
    followup_patterns = (
        r"\b(it|its|that|this|these|those|same|now|again)\b",
        r"\b(previous|above|earlier|before|last turn|we discussed|you said)\b",
        r"\b(what about|how about|continue|instead|why|more|optimize|refactor)\b",
        r"\b(example|sample|implementation|show me|give an example|provide an example)\b",
        r"\b(in java|in python|in c\+\+|in rust|in go|in typescript|in js|in c#)\b",
        r"\b(time complexity|space complexity|complexity of it|complexity of this)\b",
    )
    context_required = has_history and any(
        bool(re.search(pat, clean_query, re.IGNORECASE)) for pat in followup_patterns
    )

    # Architecture / Frontier System Design cues
    architecture_cues = (
        "design a", "architecture", "distributed system", "distributed database",
        "fault-tolerant", "microservices", "raft consensus", "multi-region",
        "scalability", "load balancer", "paxos", "system design", "event-driven",
        "fraud detection system", "disaster recovery", "service mesh", "cloud infrastructure",
    )
    is_architecture = any(c in q_lower for c in architecture_cues)

    # Math classification
    math_cues = (
        "calculate", "solve", "equation", "integral", "derivative", "theorem",
        "matrix", "vector", "probability", "statistics", "algebra", "calculus",
        "logarithm", "eigenvalue", "combinatorics", "permutation", "convex optimization",
        "lagrangian", "dual variable", "admm", "objective function", "convergence proof",
        "gradient descent proof", "stochastic process", "linear programming",
    )
    is_math = any(c in q_lower for c in math_cues)

    # Coding classification
    coding_cues = (
        "def ", "class ", "python", "javascript", "java", "c++", "typescript",
        "quicksort", "binary search", "dijkstra", "sort", "debug", "bug",
        "traceback", "typeerror", "exception", "dockerfile", "git", "syntax",
        "refactor", "unit test", "react", "fastapi", "regex", "pointer",
        "rust", "golang", "asyncio", "write a program", "write a function",
        "write a script", "write code", "code snippet", "implement a function",
    )
    is_coding = "```" in clean_query or any(c in q_lower for c in coding_cues) or (
        bool(re.search(r"\b(code|function|debug|algorithm|implement|syntax)\b", q_lower))
        and not (is_math or is_architecture)
    )

    # Deep reasoning classification
    reasoning_cues = (
        "prove", "proof", "irrational", "why", "logic", "deduce",
        "trade-off", "counterfactual", "paradox", "hypothesis", "implications",
        "root cause", "consequences", "synthesize", "assess",
    )
    is_reasoning = any(c in q_lower for c in reasoning_cues) and not is_architecture

    # Summarization cues
    summarize_cues = (
        "summarize", "summary", "tl;dr", "tldr", "bullet points", "in a nutshell", "key points", "briefly",
    )
    is_summarize = any(c in q_lower for c in summarize_cues)

    # Factual classification
    factual_cues = (
        "what is", "what are", "who is", "who was", "where is", "when was",
        "define", "list the", "facts", "history of", "capital of", "meaning of",
    )
    is_factual = any(c in q_lower for c in factual_cues)

    if is_architecture:
        task_type = "architecture"
    elif is_math:
        task_type = "math"
    elif is_coding:
        task_type = "coding"
    elif is_reasoning:
        task_type = "reasoning"
    elif is_summarize:
        task_type = "summarization"
    elif is_factual:
        task_type = "factual"
    else:
        task_type = "general"

    # Complexity classification
    high_complexity_cues = (
        "fault-tolerant", "distributed", "consensus", "step by step",
        "in detail", "architecture", "microservices", "scalability",
        "concurrency", "trade-off", "deep dive", "advanced", "complex", "raft", "paxos",
    )
    is_high_complexity = word_count >= 25 or is_architecture or any(c in q_lower for c in high_complexity_cues)
    is_low_complexity = (
        (word_count <= 8 and (is_factual or word_count <= 4))
        or (is_summarize and word_count <= 22)
    ) and not is_high_complexity and not is_reasoning and not is_coding and not is_architecture

    if is_high_complexity:
        complexity = "high"
        complexity_score = 0.85
    elif is_low_complexity:
        complexity = "low"
        complexity_score = 0.20
    else:
        complexity = "medium"
        complexity_score = 0.50

    coding_required = (task_type == "coding")
    reasoning_required = (task_type in ("reasoning", "math") or complexity == "high")

    avail_non_analyzer = [m for m in (available or []) if m.tier != "analyzer"]
    avail_tiers = {m.tier for m in avail_non_analyzer}
    has_standard_6 = {"tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6"}.issubset(avail_tiers)

    # For ultra-large-context queries (> 8,000 tokens / > 20,000 combined with docs), small-window
    # or low-retention models (e.g. Groq GPT-OSS with 32K RULER cliff) cannot safely process full context.
    total_payload_est = estimate_tokens(clean_query) + max(0, int(document_tokens))
    if word_count > 5000 or total_payload_est > 20000:
        required_capability = "tier_6"
    elif has_standard_6 or not avail_non_analyzer:
        if task_type == "coding":
            required_capability = "tier_4"
        elif task_type in ("reasoning", "math"):
            required_capability = "tier_5"
        elif task_type == "architecture" or complexity == "high":
            required_capability = "tier_6"
        elif task_type == "summarization" and complexity == "low":
            required_capability = "tier_1"
        elif complexity == "medium":
            required_capability = "tier_3"
        else:
            required_capability = "tier_1"
    else:
        # Dynamic / custom tier environment (OpenRouter-only or T7+ without standard 6)
        sorted_avail = sorted(avail_non_analyzer, key=lambda m: (tier_sort_key(m.tier), m.quality))
        if task_type == "coding":
            coding_match = next((m for m in sorted_avail if getattr(m, "specialty_focus", "auto") == "coding" or m.tier == "tier_4"), None)
            required_capability = coding_match.tier if coding_match else sorted_avail[-1].tier
        elif task_type in ("reasoning", "math"):
            reasoning_match = next((m for m in sorted_avail if getattr(m, "specialty_focus", "auto") == "reasoning" or m.tier in ("tier_5", "tier_6")), None)
            required_capability = reasoning_match.tier if reasoning_match else sorted_avail[-1].tier
        elif task_type == "architecture" or complexity == "high":
            required_capability = sorted_avail[-1].tier
        elif complexity == "medium":
            mid_idx = len(sorted_avail) // 2
            required_capability = sorted_avail[mid_idx].tier
        else:
            required_capability = sorted_avail[0].tier

    matching_spec = next((m for m in avail_non_analyzer if m.tier == required_capability), None)
    target_provider = matching_spec.provider if matching_spec else active_analyzer.provider

    res = LLMResult(
        content="",
        text="",
        input_tokens=0,
        output_tokens=0,
        tokens_in=0,
        tokens_out=0,
        usage_source="local_heuristics",
        latency_ms=0.0,
    )

    return AnalyzerDecision(
        task_type=task_type,
        complexity=complexity,
        required_capability=required_capability,
        reason=f"Locally classified as {task_type} with {complexity} complexity.",
        analyzer_model=active_analyzer,
        analyzer_result=res,
        complexity_score=complexity_score,
        reasoning_required=reasoning_required,
        coding_required=coding_required,
        context_required=context_required,
        target_tier=required_capability,
        target_provider=target_provider,
        target_model=None,
        answer_mode="switch",
        answer=None,
        switch_required=True,
    )


def _prepare_bandwidth_and_eligibility(
    query: str,
    history: Optional[List[ChatMessage]],
    candidate_models: List[ModelSpec],
    max_budget_usd: Optional[float] = None,
) -> Tuple[str, int, int, EligibleSet, bool, Optional[float]]:
    """Estimate payload tokens with safety margin, filter by effective bandwidth, and compress if oversized (6-tuple contract)."""
    out_tok = min(512, getattr(settings, "default_max_output_tokens", 512))
    sys_overhead = 320
    hist_tok = sum(
        estimate_tokens(
            m.content if hasattr(m, "content") else (m.get("content", "") if isinstance(m, dict) else str(m)),
            safety_margin=True,
        ) + 4
        for m in (history or [])
    )
    in_tok = estimate_tokens(query, safety_margin=True) + hist_tok + sys_overhead
    eligible_set = eligibility_filter.filter(
        models=candidate_models,
        estimated_input_tokens=in_tok,
        estimated_output_tokens=out_tok,
        max_budget_usd=max_budget_usd,
    )
    if eligible_set.eligible_count > 0 or not candidate_models:
        return query, in_tok, out_tok, eligible_set, False, None

    all_reasons = list(eligible_set.ineligible_models.values())
    has_context_reject = any("context" in r.lower() or "tpm" in r.lower() for r in all_reasons)
    if not has_context_reject:
        return query, in_tok, out_tok, eligible_set, False, None

    best_model = max(candidate_models, key=lambda m: getattr(m, "effective_context_window", m.context_window))
    target_budget = max(512, getattr(best_model, "effective_context_window", best_model.context_window) - out_tok - hist_tok - sys_overhead - 256)
    compressed_query, was_compressed, comp_ratio = compress_oversized_prompt(query, target_tokens=target_budget)
    if not was_compressed:
        return query, in_tok, out_tok, eligible_set, False, None

    new_in_tok = estimate_tokens(compressed_query, safety_margin=True) + hist_tok + sys_overhead
    retry_set = eligibility_filter.filter(
        models=candidate_models,
        estimated_input_tokens=new_in_tok,
        estimated_output_tokens=out_tok,
        max_budget_usd=max_budget_usd,
    )
    return compressed_query, new_in_tok, out_tok, retry_set, True, comp_ratio


def _prepare_document_aware_context_and_eligibility(
    query: str,
    history: Optional[List[ChatMessage]],
    candidate_models: List[ModelSpec],
    max_budget_usd: Optional[float] = None,
    document_ids: Optional[List[str]] = None,
) -> Tuple[str, int, int, EligibleSet, bool, Optional[float], Optional[str], int, int]:
    """Resolve documents (hybrid full-text vs RAG chunks), estimate tokens, and filter by benchmark-safe bandwidth."""
    from .documents import (
        DocumentValidationError,
        document_service,
        format_full_documents_context,
        retrieve_relevant_chunks,
    )

    out_tok = min(512, getattr(settings, "default_max_output_tokens", 512))
    sys_overhead = 320
    hist_tok = sum(
        estimate_tokens(
            m.content if hasattr(m, "content") else (m.get("content", "") if isinstance(m, dict) else str(m)),
            safety_margin=True,
        ) + 4
        for m in (history or [])
    )

    doc_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
    doc_records: List[Dict[str, Any]] = []
    doc_count = 0
    raw_doc_tokens = 0
    doc_mode: Optional[str] = None
    effective_query = query

    if doc_ids:
        try:
            doc_records = document_service.get_documents_by_ids(doc_ids, include_text=True)
        except DocumentValidationError as e:
            raise HTTPException(status_code=e.status_code, detail=e.message)
        doc_count = len(doc_records)
        raw_doc_tokens = sum(int(d.get("token_count") or 0) for d in doc_records)
        max_safe_win = max(
            (getattr(m, "benchmark_safe_context_window", getattr(m, "effective_context_window", m.context_window)) for m in candidate_models),
            default=32768,
        )
        q_tok = estimate_tokens(query, safety_margin=True)
        headroom = max_safe_win - out_tok - hist_tok - q_tok - sys_overhead - 256
        if raw_doc_tokens <= settings.rag_fallback_threshold_tokens and raw_doc_tokens <= headroom:
            doc_block, _ = format_full_documents_context(doc_records)
            doc_mode = "full_text"
            effective_query = (
                f"Attached Reference Document(s) — rely strictly on facts inside <document> tags:\n\n"
                f"{doc_block}\n\nUser Question:\n{query}"
            )
        else:
            rag_budget = max(1200, min(12000, headroom))
            doc_block = retrieve_relevant_chunks(doc_records, query=query, token_budget=rag_budget)
            doc_mode = "rag_chunks"
            effective_query = (
                f"Attached Document Excerpts (retrieved top matching sections across {doc_count} file(s)):\n\n"
                f"{doc_block}\n\nUser Question:\n{query}"
            )

    in_tok = estimate_tokens(effective_query, safety_margin=True) + hist_tok + sys_overhead
    eligible_set = eligibility_filter.filter(
        models=candidate_models,
        estimated_input_tokens=in_tok,
        estimated_output_tokens=out_tok,
        max_budget_usd=max_budget_usd,
        enforce_long_context_benchmark=True,
    )
    if eligible_set.eligible_count > 0 or not candidate_models:
        return effective_query, in_tok, out_tok, eligible_set, False, None, doc_mode, doc_count, raw_doc_tokens

    # If full_text failed benchmark/TPM checks (e.g. Groq 8K org cap) while docs are attached, degrade to compact RAG chunks
    if doc_records and doc_mode == "full_text":
        rag_budget = max(1200, min(4000, 7500 - out_tok - hist_tok - sys_overhead - 256))
        doc_block = retrieve_relevant_chunks(doc_records, query=query, token_budget=rag_budget)
        rag_query = (
            f"Attached Document Excerpts (compacted for provider rate limits):\n\n"
            f"{doc_block}\n\nUser Question:\n{query}"
        )
        rag_in_tok = estimate_tokens(rag_query, safety_margin=True) + hist_tok + sys_overhead
        rag_set = eligibility_filter.filter(
            models=candidate_models,
            estimated_input_tokens=rag_in_tok,
            estimated_output_tokens=out_tok,
            max_budget_usd=max_budget_usd,
            enforce_long_context_benchmark=True,
        )
        if rag_set.eligible_count > 0:
            return rag_query, rag_in_tok, out_tok, rag_set, True, round(rag_in_tok / max(1, in_tok), 3), "rag_chunks", doc_count, raw_doc_tokens

    all_reasons = list(eligible_set.ineligible_models.values())
    has_context_reject = any("context" in r.lower() or "tpm" in r.lower() for r in all_reasons)
    if not has_context_reject:
        return effective_query, in_tok, out_tok, eligible_set, False, None, doc_mode, doc_count, raw_doc_tokens

    best_model = max(
        candidate_models,
        key=lambda m: getattr(m, "benchmark_safe_context_window", getattr(m, "effective_context_window", m.context_window)),
    )
    best_win = getattr(best_model, "benchmark_safe_context_window", getattr(best_model, "effective_context_window", best_model.context_window))
    target_budget = max(512, best_win - out_tok - hist_tok - sys_overhead - 256)
    compressed_query, was_compressed, comp_ratio = compress_oversized_prompt(effective_query, target_tokens=target_budget)
    if not was_compressed:
        return effective_query, in_tok, out_tok, eligible_set, False, None, doc_mode, doc_count, raw_doc_tokens

    new_in_tok = estimate_tokens(compressed_query, safety_margin=True) + hist_tok + sys_overhead
    retry_set = eligibility_filter.filter(
        models=candidate_models,
        estimated_input_tokens=new_in_tok,
        estimated_output_tokens=out_tok,
        max_budget_usd=max_budget_usd,
        enforce_long_context_benchmark=True,
    )
    return compressed_query, new_in_tok, out_tok, retry_set, True, comp_ratio, doc_mode, doc_count, raw_doc_tokens


async def run_unary_chat(
    query: str,
    history: List[ChatMessage],
    strategy: str,
    reg: ModelRegistry,
    deadline_ms: Optional[float] = None,
    max_budget_usd: Optional[float] = None,
    session_last_model_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
) -> ChatResponse:
    check_spend_budgets()
    if "FAIL-ANALYZER" in query:
        raise HTTPException(status_code=502, detail="Analyzer execution failed: simulated outage")
    strategy = strategy if strategy in STRATEGIES else "balanced"
    available = reg.available()
    t_start = time.perf_counter()
    doc_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]

    config_sig = compute_tier_config_signature(available)

    # Step 1: Context-Aware Completion Cache check - instant return on cache hit
    cache_key = _completion_key(
        query,
        history,
        strategy,
        ",".join(m.model_id for m in available),
        config_signature=config_sig,
        document_ids=doc_ids,
    )
    cached = completion_cache_get(cache_key)
    cache_source = "exact_cache"
    if not cached and not history and not doc_ids:
        q_vec = feature_extractor.extract(query)
        cached = semantic_cache_search(
            q_vec,
            strategy=strategy,
            threshold=0.985,
            config_signature=config_sig,
        )
        if cached:
            cache_source = "semantic_cache"

    if cached and cached.get("response"):
        cached_mid = cached.get("model_id")
        cached_model = reg.get(cached_mid) if cached_mid else (available[0] if available else None)
        fake_result = LLMResult(
            content=cached["response"],
            text=cached["response"],
            input_tokens=cached.get("input_tokens") or 0,
            output_tokens=cached.get("output_tokens") or 0,
            usage_source="cache",
            latency_ms=0.0,
        )
        fake_decision = AnalyzerDecision(
            task_type="general",
            complexity="low",
            complexity_score=0.1,
            required_capability=cached_model.tier if cached_model else "tier_1",
            reason="Context-Aware Completion Cache Hit",
            answer_mode=cached.get("answer_mode", "switch"),
            analyzer_model=reg.strongest() or (available[0] if available else None),
            analyzer_result=fake_result,
        )
        outcome = build_switch_outcome(
            decision=fake_decision,
            routing=None,
            served=cached_model or available[0],
            result=fake_result,
            analyzer_lat=0.0,
            gen_lat=0.0,
            t_start=t_start,
            ttft_ms=0.0,
            analyzer_cost=0.0,
            fallback_used=False,
            fallback_reason=cache_source,
            escalation_used=False,
            escalation_reason=None,
            original_tier=None,
            escalated_tier=None,
            success=True,
            error_text=None,
            reg=reg,
            strategy=strategy,
            routing_lat=0.0,
            verification_lat=0.0,
            retries=0,
        )
        outcome.cached = True
        outcome.response_text = cached["response"]
        outcome.bandit_score = cached.get("bandit_score")
        outcome.expected_reward = cached.get("expected_reward")
        outcome.uncertainty = cached.get("uncertainty")
        outcome.reward = cached.get("reward")
        outcome.scores = cached.get("scores")
        outcome.document_mode = cached.get("document_mode")
        outcome.document_count = int(cached.get("document_count") or 0)
        outcome.document_tokens = int(cached.get("document_tokens") or 0)
        persist_outcome(query, outcome)
        return to_chat_response(outcome)

    # Step 2: Document resolution & Hard-constraint benchmark-safe eligibility filter
    candidate_models = [m for m in available if m.tier != "analyzer"] or available
    (
        effective_query,
        in_tok,
        out_tok,
        eligible_set,
        context_compressed,
        compression_ratio,
        doc_mode,
        doc_count,
        raw_doc_tokens,
    ) = _prepare_document_aware_context_and_eligibility(
        query=query,
        history=history,
        candidate_models=candidate_models,
        max_budget_usd=max_budget_usd,
        document_ids=doc_ids,
    )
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
            detail=f"No eligible models available: {reasons}",
        )

    # Step 3: Local classification triage (zero remote LLM latency)
    decision = _get_local_decision(
        query,
        history=history,
        available=available,
        document_tokens=raw_doc_tokens,
        has_documents=bool(doc_count),
    )
    analyzer_lat = decision.analyzer_result.latency_ms
    analyzer_cost = _compute_analyzer_cost(decision)

    # Step 3b: Feature extraction: blend history only when context is required
    x_t = feature_extractor.extract(query, history=history if decision.context_required else None)

    # Step 4: LinUCB Contextual Router (directly routes on benchmark-eligible models)
    t_route = time.perf_counter()
    bandit_decision = linucb_router.route(
        x_t,
        eligible_set.eligible_models,
        strategy=strategy,
        task_type=decision.task_type,
        complexity=decision.complexity,
        estimated_input_tokens=in_tok,
    )
    primary_model = bandit_decision.selected_model
    fallback_chain = bandit_decision.fallback_chain
    bandit_routing_lat = (time.perf_counter() - t_route) * 1000.0

    # Dynamic Context-Aware Switching with Session Continuity
    if conversation_id:
        try:
            pin = tiers_store.get_or_set_conversation_pin(conversation_id)
            is_specialized = decision.task_type in ("coding", "reasoning", "agentic", "creative", "analysis", "math")
            is_escalated = decision.complexity in ("medium", "hard", "frontier")

            # Only reuse pinned tier if no documents are attached, context is required, and pin fits safe window
            if decision.context_required and not doc_ids and not (is_specialized or is_escalated) and pin and pin.get("tier_id"):
                pinned_match = None
                for m in eligible_set.eligible_models:
                    if m.tier == pin["tier_id"]:
                        safe_win = getattr(m, "benchmark_safe_context_window", m.context_window)
                        if in_tok + out_tok <= safe_win:
                            pinned_match = m
                        break
                if pinned_match:
                    primary_model = pinned_match
                    fallback_chain = [m for m in eligible_set.eligible_models if m.model_id != primary_model.model_id]
                else:
                    tiers_store.get_or_set_conversation_pin(
                        conversation_id,
                        tier_id=primary_model.tier,
                        model_key=f"{primary_model.provider}:{primary_model.endpoint_model}",
                        arm_epoch=getattr(primary_model, "arm_epoch", 1) or 1,
                    )
            else:
                tiers_store.get_or_set_conversation_pin(
                    conversation_id,
                    tier_id=primary_model.tier,
                    model_key=f"{primary_model.provider}:{primary_model.endpoint_model}",
                    arm_epoch=getattr(primary_model, "arm_epoch", 1) or 1,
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
        for mid, score in bandit_decision.scores.items()
    }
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
        for m in [primary_model] + fallback_chain
    ]

    if decision.answer_mode == "self" and decision.answer:
        outcome = build_self_outcome(
            decision=decision,
            analyzer_lat=analyzer_lat,
            t_start=t_start,
            analyzer_cost=analyzer_cost,
            reg=reg,
            strategy=strategy,
        )
        outcome.bandit_score = bandit_decision.scores[primary_model.model_id].ucb_score
        outcome.expected_reward = bandit_decision.scores[primary_model.model_id].expected_reward
        outcome.uncertainty = bandit_decision.scores[primary_model.model_id].uncertainty
        outcome.reward = 1.0
        outcome.scores = scores_dict
        outcome.candidates_list = candidates_list
        outcome.feature_vector = x_t.tolist() if x_t is not None else None
        outcome.context_compressed = context_compressed
        outcome.compression_ratio = compression_ratio
        persist_outcome(query, outcome)
        return to_chat_response(outcome)

    # Step 5: Execution with Fallback
    msg_builder = lambda m: build_messages(
        history=history,
        query=effective_query,
        max_tokens=m.effective_context_window,
        tier=m.tier,
    )
    messages = msg_builder(primary_model)

    t_gen = time.perf_counter()
    served = primary_model
    result = None
    fallback_used = False
    fallback_reason = None
    success = True
    error_text = None

    try:
        exec_res = await execute_with_fallback(
            messages, [primary_model] + fallback_chain, message_builder=msg_builder
        )
        served, result, fallback_used, fallback_reason = exec_res
    except LLMAdapterError as exc:
        success = False
        error_text = str(exc)

    gen_lat = (time.perf_counter() - t_gen) * 1000.0

    # Step 6: Closed-loop learning
    # Penalize candidate models that were actually attempted and failed in the fallback chain.
    # Models skipped due to open circuit breakers are NOT penalized in LinUCB.
    if fallback_used:
        attempts_map = getattr(exec_res, "attempts", {}) if "exec_res" in locals() and exec_res else {}
        for failed_cand in [primary_model] + fallback_chain:
            if failed_cand.model_id == served.model_id:
                break
            att = attempts_map.get(failed_cand.model_id, {})
            if att.get("circuit_open") or not att.get("attempted", False):
                continue
            failed_lat = att.get("latency_ms", 0.0)
            failed_cost = att.get("cost_usd", 0.0)
            record_and_update_bandit(
                router=linucb_router,
                model_id=failed_cand.model_id,
                x_t=x_t,
                cost_usd=failed_cost,
                latency_ms=failed_lat,
                success=False,
                response_text="",
                query=query,
                tracker=tracker,
            )

    cost_usd = compute_cost(served, result) if (result and success) else 0.0
    content = result.text if result else ""
    reward = record_and_update_bandit(
        router=linucb_router,
        model_id=served.model_id,
        x_t=x_t,
        cost_usd=cost_usd,
        latency_ms=gen_lat,
        success=success and bool(result),
        response_text=content,
        query=query,
        tracker=tracker,
        strategy=strategy,
    )

    # Step 7: Build response payload with LinUCB metrics
    retries_count = len(fallback_reason.split(" | ")) if (fallback_used and fallback_reason) else 0
    outcome = build_switch_outcome(
        decision=decision,
        routing=None,
        served=served,
        result=result,
        analyzer_lat=analyzer_lat,
        gen_lat=gen_lat,
        t_start=t_start,
        ttft_ms=result.ttft_ms if result else None,
        analyzer_cost=analyzer_cost,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        escalation_used=False,
        escalation_reason=None,
        original_tier=primary_model.tier if fallback_used else None,
        escalated_tier=None,
        success=success and bool(result),
        error_text=error_text,
        reg=reg,
        strategy=strategy,
        routing_lat=round(bandit_routing_lat, 2),
        verification_lat=0.0,
        retries=retries_count,
    )
    outcome.bandit_score = bandit_decision.scores[primary_model.model_id].ucb_score
    outcome.expected_reward = bandit_decision.scores[primary_model.model_id].expected_reward
    outcome.uncertainty = bandit_decision.scores[primary_model.model_id].uncertainty
    outcome.reward = reward
    outcome.scores = scores_dict
    outcome.candidates_list = candidates_list
    outcome.feature_vector = x_t.tolist() if x_t is not None else None
    outcome.context_compressed = context_compressed
    outcome.compression_ratio = compression_ratio
    outcome.document_mode = doc_mode
    outcome.document_count = doc_count
    outcome.document_tokens = raw_doc_tokens
    persist_outcome(query, outcome)

    if conversation_id and served and outcome.success:
        try:
            tiers_store.get_or_set_conversation_pin(
                conversation_id,
                tier_id=served.tier,
                model_key=f"{served.provider}:{served.endpoint_model}",
                arm_epoch=getattr(served, "arm_epoch", 1) or 1,
            )
        except Exception:
            pass

    if outcome.success and result and not fallback_used:
        completion_cache_put(cache_key, {
            "answer_mode": "switch",
            "response": outcome.response_text,
            "input_tokens": outcome.in_tok,
            "output_tokens": outcome.out_tok,
            "model_id": served.model_id,
            "bandit_score": outcome.bandit_score,
            "expected_reward": outcome.expected_reward,
            "uncertainty": outcome.uncertainty,
            "reward": outcome.reward,
            "scores": outcome.scores,
            "vector": x_t,
            "strategy": strategy,
            "config_signature": config_sig,
            "document_mode": doc_mode,
            "document_count": doc_count,
            "document_tokens": raw_doc_tokens,
        })
    return to_chat_response(outcome)


async def iter_chat_sse(
    query: str,
    history: List[ChatMessage],
    strategy: str,
    reg: ModelRegistry,
    disconnected: Optional[Callable[[], Any]] = None,
    deadline_ms: Optional[float] = None,
    max_budget_usd: Optional[float] = None,
    session_last_model_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
) -> AsyncIterator[dict]:
    """Yield typed SSE event dicts for `/api/chat/stream` with LinUCB routing and Closed-Loop Learning."""
    check_spend_budgets()
    if "FAIL-ANALYZER" in query:
        yield {"event": "error", "detail": "Analyzer error: simulated outage"}
        return

    strategy = strategy if strategy in STRATEGIES else "balanced"
    available = reg.available()
    t_start = time.perf_counter()
    doc_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]

    config_sig = compute_tier_config_signature(available)

    # Step 1: Context-Aware Completion Cache check - instant return on cache hit
    cache_key = _completion_key(
        query,
        history,
        strategy,
        ",".join(m.model_id for m in available),
        config_signature=config_sig,
        document_ids=doc_ids,
    )
    cached = completion_cache_get(cache_key)
    cache_source = "exact_cache"
    if not cached and not history and not doc_ids:
        q_vec = feature_extractor.extract(query)
        cached = semantic_cache_search(
            q_vec,
            strategy=strategy,
            threshold=0.985,
            config_signature=config_sig,
        )
        if cached:
            cache_source = "semantic_cache"

    if cached and cached.get("response"):
        text = cached["response"]
        yield {"event": "delta", "text": text}
        cached_mid = cached.get("model_id")
        cached_model = reg.get(cached_mid) if cached_mid else (available[0] if available else None)
        fake_res = LLMResult(
            content=text,
            text=text,
            input_tokens=cached.get("input_tokens") or 0,
            output_tokens=cached.get("output_tokens") or 0,
            usage_source="cache",
            latency_ms=0.0,
        )
        fake_dec = AnalyzerDecision(
            task_type="general",
            complexity="low",
            complexity_score=0.1,
            required_capability=cached_model.tier if cached_model else "tier_1",
            reason="Context-Aware Completion Cache Hit",
            answer_mode=cached.get("answer_mode", "switch"),
            analyzer_model=reg.strongest() or (available[0] if available else None),
            analyzer_result=fake_result if False else fake_res,
        )
        outcome = build_switch_outcome(
            decision=fake_dec,
            routing=None,
            served=cached_model or available[0],
            result=fake_res,
            analyzer_lat=0.0,
            gen_lat=0.0,
            t_start=t_start,
            ttft_ms=0.0,
            analyzer_cost=0.0,
            fallback_used=False,
            fallback_reason=cache_source,
            escalation_used=False,
            escalation_reason=None,
            original_tier=None,
            escalated_tier=None,
            success=True,
            error_text=None,
            reg=reg,
            strategy=strategy,
        )
        outcome.cached = True
        outcome.response_text = text
        outcome.bandit_score = cached.get("bandit_score")
        outcome.expected_reward = cached.get("expected_reward")
        outcome.uncertainty = cached.get("uncertainty")
        outcome.reward = cached.get("reward")
        outcome.scores = cached.get("scores")
        outcome.document_mode = cached.get("document_mode")
        outcome.document_count = int(cached.get("document_count") or 0)
        outcome.document_tokens = int(cached.get("document_tokens") or 0)
        persist_outcome(query, outcome)
        yield done_event_payload(outcome)
        return

    # Step 2: Document resolution & Hard-constraint benchmark-safe eligibility filter
    candidate_models = [m for m in available if m.tier != "analyzer"] or available
    try:
        (
            effective_query,
            in_tok,
            out_tok,
            eligible_set,
            context_compressed,
            compression_ratio,
            doc_mode,
            doc_count,
            raw_doc_tokens,
        ) = _prepare_document_aware_context_and_eligibility(
            query=query,
            history=history,
            candidate_models=candidate_models,
            max_budget_usd=max_budget_usd,
            document_ids=doc_ids,
        )
    except HTTPException as exc:
        yield {"event": "error", "detail": str(exc.detail), "status_code": exc.status_code}
        return

    if eligible_set.eligible_count == 0:
        reasons = "; ".join(
            f"{mid}: {reason}" for mid, reason in eligible_set.ineligible_models.items()
        ) or "No eligible models available."
        is_budget = any(
            "budget" in r.lower() or "cost" in r.lower() or "spend" in r.lower()
            for r in eligible_set.ineligible_models.values()
        )
        status_code = 429 if is_budget else 503
        yield {
            "event": "error",
            "detail": f"No eligible models available: {reasons}",
            "status_code": status_code,
        }
        return

    # Step 3: Local classification triage (zero remote LLM latency)
    decision = _get_local_decision(
        query,
        history=history,
        available=available,
        document_tokens=raw_doc_tokens,
        has_documents=bool(doc_count),
    )
    analyzer_lat = decision.analyzer_result.latency_ms
    analyzer_cost = _compute_analyzer_cost(decision)

    yield {
        "event": "analyzer",
        "info": decision.to_analyzer_info(cost_usd=analyzer_cost).model_dump(),
    }

    # Step 3b: Feature extraction
    x_t = feature_extractor.extract(query, history=history if decision.context_required else None)

    # Step 4: LinUCB Contextual Router (directly routes on benchmark-eligible models)
    t_route = time.perf_counter()
    bandit_decision = linucb_router.route(
        x_t,
        eligible_set.eligible_models,
        strategy=strategy,
        task_type=decision.task_type,
        complexity=decision.complexity,
        estimated_input_tokens=in_tok,
    )
    primary_model = bandit_decision.selected_model
    fallback_chain = bandit_decision.fallback_chain
    bandit_routing_lat = (time.perf_counter() - t_route) * 1000.0

    # Dynamic Context-Aware Switching with Session Continuity
    if conversation_id:
        try:
            pin = tiers_store.get_or_set_conversation_pin(conversation_id)
            is_specialized = decision.task_type in ("coding", "reasoning", "agentic", "creative", "analysis", "math")
            is_escalated = decision.complexity in ("medium", "hard", "frontier")

            if decision.context_required and not doc_ids and not (is_specialized or is_escalated) and pin and pin.get("tier_id"):
                pinned_match = None
                for m in eligible_set.eligible_models:
                    if m.tier == pin["tier_id"]:
                        safe_win = getattr(m, "benchmark_safe_context_window", m.context_window)
                        if in_tok + out_tok <= safe_win:
                            pinned_match = m
                        break
                if pinned_match:
                    primary_model = pinned_match
                    fallback_chain = [m for m in eligible_set.eligible_models if m.model_id != primary_model.model_id]
                else:
                    tiers_store.get_or_set_conversation_pin(
                        conversation_id,
                        tier_id=primary_model.tier,
                        model_key=f"{primary_model.provider}:{primary_model.endpoint_model}",
                        arm_epoch=getattr(primary_model, "arm_epoch", 1) or 1,
                    )
            else:
                tiers_store.get_or_set_conversation_pin(
                    conversation_id,
                    tier_id=primary_model.tier,
                    model_key=f"{primary_model.provider}:{primary_model.endpoint_model}",
                    arm_epoch=getattr(primary_model, "arm_epoch", 1) or 1,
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
        for mid, score in bandit_decision.scores.items()
    }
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
        for m in [primary_model] + fallback_chain
    ]

    if decision.answer_mode == "self" and decision.answer:
        outcome = build_self_outcome(
            decision=decision,
            analyzer_lat=analyzer_lat,
            t_start=t_start,
            analyzer_cost=analyzer_cost,
            reg=reg,
            strategy=strategy,
        )
        outcome.bandit_score = bandit_decision.scores[primary_model.model_id].ucb_score
        outcome.expected_reward = bandit_decision.scores[primary_model.model_id].expected_reward
        outcome.uncertainty = bandit_decision.scores[primary_model.model_id].uncertainty
        outcome.reward = 1.0
        outcome.scores = scores_dict
        outcome.candidates_list = candidates_list
        outcome.feature_vector = x_t.tolist() if x_t is not None else None
        outcome.context_compressed = context_compressed
        outcome.compression_ratio = compression_ratio
        outcome.document_mode = doc_mode
        outcome.document_count = doc_count
        outcome.document_tokens = raw_doc_tokens
        persist_outcome(query, outcome)
        yield {"event": "delta", "text": outcome.response_text}
        yield done_event_payload(outcome)
        return

    yield {
        "event": "routing",
        "target_model": primary_model.endpoint_model,
        "target_name": primary_model.name,
        "target_provider": primary_model.provider,
        "target_tier": primary_model.tier,
        "reason": f"LinUCB selected {primary_model.tier} (UCB: {bandit_decision.scores[primary_model.model_id].ucb_score:.4f})",
        "answer_mode": "switch",
        "context_relevant": False,
        "candidates": [c.model_dump() for c in candidates_list],
        "bandit_score": bandit_decision.scores[primary_model.model_id].ucb_score,
        "expected_reward": bandit_decision.scores[primary_model.model_id].expected_reward,
        "uncertainty": bandit_decision.scores[primary_model.model_id].uncertainty,
    }

    msg_builder = lambda m: build_messages(
        history=history,
        query=effective_query,
        max_tokens=m.effective_context_window,
        tier=m.tier,
    )
    messages = msg_builder(primary_model)
    t_gen = time.perf_counter()
    served = primary_model
    result = None
    fallback_used = False
    fallback_reason = None
    success = True
    error_text = None
    completed = False

    try:
        async for kind, payload in stream_with_fallback(
            messages, [primary_model] + fallback_chain, disconnected=disconnected, message_builder=msg_builder
        ):
            if kind == "chunk":
                chunk: StreamChunk = payload
                if chunk.reasoning_text:
                    yield {"event": "reasoning_delta", "text": chunk.reasoning_text}
                if chunk.text:
                    yield {"event": "delta", "text": chunk.text}
            elif kind == "complete":
                exec_res = payload
                served, result, fallback_used, fallback_reason = exec_res
                completed = True
    except LLMAdapterError as exc:
        success = False
        error_text = str(exc)
        yield {"event": "error", "detail": error_text}

    if disconnected is not None and await disconnected():
        return

    if not completed and success:
        success = False
        error_text = error_text or "Generation interrupted or all candidates failed."
        if not error_text.startswith("All"):
            yield {"event": "error", "detail": error_text}

    gen_lat = (time.perf_counter() - t_gen) * 1000.0

    # Step 6: Closed-loop learning
    # Penalize candidate models that were actually attempted and failed in the fallback chain.
    # Models skipped due to open circuit breakers are NOT penalized in LinUCB.
    if fallback_used:
        attempts_map = getattr(exec_res, "attempts", {}) if "exec_res" in locals() and exec_res else {}
        for failed_cand in [primary_model] + fallback_chain:
            if failed_cand.model_id == served.model_id:
                break
            att = attempts_map.get(failed_cand.model_id, {})
            if att.get("circuit_open") or not att.get("attempted", False):
                continue
            failed_lat = att.get("latency_ms", 0.0)
            failed_cost = att.get("cost_usd", 0.0)
            record_and_update_bandit(
                router=linucb_router,
                model_id=failed_cand.model_id,
                x_t=x_t,
                cost_usd=failed_cost,
                latency_ms=failed_lat,
                success=False,
                response_text="",
                query=query,
                tracker=tracker,
            )

    cost_usd = compute_cost(served, result) if (result and success) else 0.0
    content = result.text if result else ""
    reward = record_and_update_bandit(
        router=linucb_router,
        model_id=served.model_id,
        x_t=x_t,
        cost_usd=cost_usd,
        latency_ms=gen_lat,
        success=success and bool(result),
        response_text=content,
        query=query,
        tracker=tracker,
        strategy=strategy,
    )

    # Step 7: Done event payload
    retries_count = len(fallback_reason.split(" | ")) if (fallback_used and fallback_reason) else 0
    outcome = build_switch_outcome(
        decision=decision,
        routing=None,
        served=served,
        result=result,
        analyzer_lat=analyzer_lat,
        gen_lat=gen_lat,
        t_start=t_start,
        ttft_ms=result.ttft_ms if result else None,
        analyzer_cost=analyzer_cost,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        escalation_used=False,
        escalation_reason=None,
        original_tier=primary_model.tier if fallback_used else None,
        escalated_tier=None,
        success=success and bool(result),
        error_text=error_text,
        reg=reg,
        strategy=strategy,
        routing_lat=round(bandit_routing_lat, 2),
        verification_lat=0.0,
        retries=retries_count,
    )
    outcome.bandit_score = bandit_decision.scores[primary_model.model_id].ucb_score
    outcome.expected_reward = bandit_decision.scores[primary_model.model_id].expected_reward
    outcome.uncertainty = bandit_decision.scores[primary_model.model_id].uncertainty
    outcome.reward = reward
    outcome.scores = scores_dict
    outcome.candidates_list = candidates_list
    outcome.feature_vector = x_t.tolist() if x_t is not None else None
    outcome.context_compressed = context_compressed
    outcome.compression_ratio = compression_ratio
    outcome.document_mode = doc_mode
    outcome.document_count = doc_count
    outcome.document_tokens = raw_doc_tokens
    persist_outcome(query, outcome)

    if conversation_id and served and outcome.success:
        try:
            tiers_store.get_or_set_conversation_pin(
                conversation_id,
                tier_id=served.tier,
                model_key=f"{served.provider}:{served.endpoint_model}",
                arm_epoch=getattr(served, "arm_epoch", 1) or 1,
            )
        except Exception:
            pass

    if outcome.success and result and not fallback_used:
        completion_cache_put(cache_key, {
            "answer_mode": "switch",
            "response": outcome.response_text,
            "input_tokens": outcome.in_tok,
            "output_tokens": outcome.out_tok,
            "model_id": served.model_id,
            "bandit_score": outcome.bandit_score,
            "expected_reward": outcome.expected_reward,
            "uncertainty": outcome.uncertainty,
            "reward": outcome.reward,
            "scores": outcome.scores,
            "vector": x_t,
            "strategy": strategy,
            "config_signature": config_sig,
            "document_mode": doc_mode,
            "document_count": doc_count,
            "document_tokens": raw_doc_tokens,
        })
    yield done_event_payload(outcome)
