"""8-D Capability Profiler, Role/Rationale Synthesizer & Pareto Tier Recommender (ContextRoute Task 3.3).

Provides:
- 8-D capability vector computation across coding, deep_reasoning, math_logic, fast_routine,
  architecture_synthesis, long_context, agentic_tool_use, and creative_writing.
- Staleness decay with tau = 60.0 days.
- Tool gating strictly forcing agentic_tool_use to 0.0 when supports_tools is False (decoupled from coding).
- Empirical-CDF percentile normalization in [0.0, 1.0].
- Separate Pareto frontiers for free/local vs paid models with effective cost C_eff = C + kappa * TTFT_sec.
- Meta-router exclusion (openrouter/auto, dynamic pricing) and dominated_by tagging.
- Factual suggested role and routing rationale with zero fabricated metrics (3-tier confidence ladder).
- Dynamic tier recommendation with deduplication and progressive hierarchy.
- Thread-safe persistence in SQLite model_capabilities table with in-memory test isolation.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from . import model_matcher
from . import tracker as tracker_mod

logger = logging.getLogger(__name__)

# Constants
CAPABILITY_DIMENSIONS: tuple[str, ...] = (
    "coding",
    "deep_reasoning",
    "math_logic",
    "fast_routine",
    "architecture_synthesis",
    "long_context",
    "agentic_tool_use",
    "creative_writing",
)

ROLE_MAP: dict[str, str] = {
    "coding": "Code Synthesis & Engineering Specialist",
    "deep_reasoning": "Deep Reasoning & Logic Specialist",
    "agentic_tool_use": "Agentic Tool Orchestrator",
    "fast_routine": "High-Throughput Routine Specialist",
    "architecture_synthesis": "Systems Architecture & Planning Lead",
    "math_logic": "Quantitative & Math Specialist",
    "creative_writing": "Creative Synthesis & Composition Specialist",
    "long_context": "Long-Context Document Specialist",
}

TAU_DECAY_DAYS: float = 60.0
SECONDS_PER_DAY: float = 86400.0
KAPPA_DEFAULT: float = 0.50  # $/Mtok per second for TTFT in effective cost C_eff

KNOWN_FAMILIES: set[str] = {
    "claude",
    "gpt",
    "llama",
    "gemini",
    "deepseek",
    "qwen",
    "mistral",
    "mixtral",
    "gemma",
    "phi",
    "command",
}


def _get_active_tracker() -> Any:
    """Dynamically resolves the active tracker instance across packaging and test roots."""
    for mod_name in ("app.tracker", "backend.app.tracker"):
        mod = sys.modules.get(mod_name)
        if mod and hasattr(mod, "tracker") and mod.tracker is not None:
            val = getattr(mod.tracker, "_db_path", None)
            if val is not None and str(val) == ":memory:":
                return mod.tracker

    t = getattr(tracker_mod, "tracker", None)
    if t is not None:
        return t

    for mod_name in ("app.tracker", "backend.app.tracker"):
        mod = sys.modules.get(mod_name)
        if mod and hasattr(mod, "tracker") and mod.tracker is not None:
            return mod.tracker
    raise RuntimeError("No active Tracker instance found")


def compute_staleness_weight(record_time: Optional[float], now: Optional[float] = None) -> float:
    """Computes exponential staleness decay weight w = exp(-Delta_t / tau) with tau = 60 days."""
    if now is None:
        now = time.time()
    if record_time is None:
        return 1.0
    delta_days = max(0.0, (now - float(record_time)) / SECONDS_PER_DAY)
    return math.exp(-delta_days / TAU_DECAY_DAYS)


@dataclass
class CapabilityProfile:
    model_key: str
    capabilities: Dict[str, float]
    suggested_role: str
    routing_rationale: str
    benchmark_confidence: str  # "high" | "medium" | "low"
    benchmark_sources: List[str] = field(default_factory=list)
    pareto_status: str = "unranked"  # "optimal" | "dominated" | "excluded" | "unranked"
    dominated_by: Optional[str] = None
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_key": self.model_key,
            "capabilities": dict(self.capabilities),
            "suggested_role": self.suggested_role,
            "routing_rationale": self.routing_rationale,
            "benchmark_confidence": self.benchmark_confidence,
            "benchmark_sources": list(self.benchmark_sources),
            "pareto_status": self.pareto_status,
            "dominated_by": self.dominated_by,
            "updated_at": self.updated_at,
        }


def suggest_role(
    capabilities: Dict[str, float],
    model_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Deterministic suggested role based on the highest-scoring capability dimension,
    with intelligent tie-breaking based on model focus/tier rather than defaulting to coding."""
    if not capabilities:
        return "General Task Specialist"

    max_val = max(capabilities.values()) if capabilities else 0.0
    top_dims = [d for d in CAPABILITY_DIMENSIONS if abs(capabilities.get(d, 0.0) - max_val) < 1e-4]

    if len(top_dims) == 1 and max_val > 0.0:
        return ROLE_MAP.get(top_dims[0], "General Task Specialist")

    if model_info:
        specialty = str(model_info.get("specialty_focus") or "").lower()
        if specialty in ROLE_MAP:
            return ROLE_MAP[specialty]

        name_or_key = f"{model_info.get('tier_id', '')} {model_info.get('endpoint_model', '')} {model_info.get('name', '')}".lower()
        if "tier_1" in name_or_key or "flash-lite" in name_or_key or "haiku" in name_or_key:
            return "High-Throughput Routine Specialist"
        if "tier_4" in name_or_key or "qwen" in name_or_key or "coder" in name_or_key:
            return "Code Synthesis & Engineering Specialist"
        if "tier_5" in name_or_key or "120b" in name_or_key or "deepseek-r1" in name_or_key or "reason" in name_or_key:
            return "Deep Reasoning & Logic Specialist"
        if "tier_2" in name_or_key or "20b" in name_or_key:
            return "Fast Reasoning & Logic Specialist"
        if "tier_6" in name_or_key or "frontier" in name_or_key:
            return "Systems Architecture & Planning Lead"

    if max_val > 0.0 and top_dims:
        return ROLE_MAP.get(top_dims[0], "General Task Specialist")
    return "General Task Specialist"


def synthesize_routing_rationale(
    citations: List[str],
    confidence: str,
    family_name: Optional[str] = None,
) -> str:
    """Synthesizes factual routing rationale with zero fabricated metrics."""
    if confidence == "low":
        return "Cold start heuristic - warm-up in progress"

    if confidence == "medium":
        fam = family_name or "model-family"
        family_text = f"Family prior ({fam}) - awaiting direct benchmark runs"
        if citations:
            return f"{family_text}. {', '.join(citations)}"
        return family_text

    # confidence == "high"
    if citations:
        return ", ".join(citations)
    return "Multi-source verified benchmark consensus"


def compute_model_capability_raw(
    model: Dict[str, Any],
    benchmarks: Optional[List[Any]] = None,
    now: Optional[float] = None,
) -> Tuple[Dict[str, float], List[str], str, str, List[str]]:
    """Computes raw unnormalized 8-D values, verified sources, confidence, rationale, and citations."""
    if now is None:
        now = time.time()

    raw_id = str(model.get("model_id") or model.get("endpoint_model") or model.get("name") or "").strip()
    name = str(model.get("name") or "").strip()
    identity = model_matcher.parse_model_id(raw_id, name=name)
    norm_key = identity.normalized_key

    matching_records = []
    if benchmarks:
        for r in benchmarks:
            r_norm = getattr(r, "normalized_key", None)
            r_ext = getattr(r, "external_id", "")
            if r_norm == norm_key or r_ext == raw_id or model_matcher.normalize_model_id(r_ext) == norm_key:
                matching_records.append(r)

    # 1. Aggregate benchmark scores with staleness decay
    sources_seen: Set[str] = set()
    citations: List[str] = []

    coding_scores: List[Tuple[float, float]] = []  # (weight, score)
    reasoning_scores: List[Tuple[float, float]] = []
    math_scores: List[Tuple[float, float]] = []
    tool_scores: List[Tuple[float, float]] = []
    writing_scores: List[Tuple[float, float]] = []
    quality_scores: List[Tuple[float, float]] = []

    for r in matching_records:
        source = getattr(r, "source", "")
        metrics = getattr(r, "metrics", {}) or {}
        if not metrics:
            continue
        sources_seen.add(source)

        w = compute_staleness_weight(getattr(r, "fetched_at", None), now=now)

        # SWE-bench
        if source == "swe_bench":
            pr = metrics.get("pass_rate")
            if pr is not None:
                coding_scores.append((w, float(pr)))
                citations.append(f"SWE-bench {float(pr):.1f}%")

        # Aider
        elif source == "aider":
            pr2 = metrics.get("pass_rate_2")
            if pr2 is not None:
                coding_scores.append((w, float(pr2)))
                citations.append(f"Aider {float(pr2):.1f}%")

        # EvalPlus
        elif source == "evalplus":
            he = metrics.get("humaneval_plus")
            mb = metrics.get("mbpp_plus")
            if he is not None:
                coding_scores.append((w, float(he)))
                citations.append(f"EvalPlus {float(he):.1f}%")
            if mb is not None:
                coding_scores.append((w, float(mb)))

        # LiveBench
        elif source == "livebench":
            g_avg = metrics.get("global_average")
            c_avg = metrics.get("coding_average")
            r_avg = metrics.get("reasoning_average")
            m_avg = metrics.get("math_average")
            if_avg = metrics.get("if_average")
            l_avg = metrics.get("language_average")

            if g_avg is not None:
                quality_scores.append((w, float(g_avg)))
                citations.append(f"LiveBench {float(g_avg):.1f}")
            if c_avg is not None:
                coding_scores.append((w, float(c_avg)))
            if r_avg is not None:
                reasoning_scores.append((w, float(r_avg)))
            if m_avg is not None:
                math_scores.append((w, float(m_avg)))
            if if_avg is not None:
                tool_scores.append((w, float(if_avg)))
            if l_avg is not None:
                writing_scores.append((w, float(l_avg)))

        # Artificial Analysis
        elif source == "artificial_analysis":
            qi = metrics.get("quality_index")
            c = metrics.get("coding")
            r_val = metrics.get("reasoning")
            m = metrics.get("math")
            if qi is not None:
                quality_scores.append((w, float(qi)))
                citations.append(f"Artificial Analysis {float(qi):.1f}")
            if c is not None:
                coding_scores.append((w, float(c)))
            if r_val is not None:
                reasoning_scores.append((w, float(r_val)))
            if m is not None:
                math_scores.append((w, float(m)))

        # LMArena
        elif source == "lmarena":
            elo = metrics.get("arena_elo")
            if elo is not None:
                quality_scores.append((w, float(elo) / 15.0))
                citations.append(f"LMArena {int(round(float(elo)))} ELO")

    def _weighted_avg(score_list: List[Tuple[float, float]], default: float) -> float:
        if not score_list:
            return default
        total_w = sum(w for w, _ in score_list)
        if total_w <= 0:
            return default
        return sum(w * s for w, s in score_list) / total_w

    # Determine confidence level
    verified_sources = sorted(list(sources_seen))
    count_sources = len(verified_sources)
    if count_sources >= 2:
        confidence = "high"
    elif count_sources == 1:
        confidence = "medium"
    else:
        # 0 sources
        if identity.family in KNOWN_FAMILIES or identity.quant_tag is not None:
            confidence = "medium"
        else:
            confidence = "low"

    # Family text for rationale
    fam_name = f"{identity.family}-{identity.version}" if identity.version else identity.family
    rationale = synthesize_routing_rationale(citations, confidence, family_name=fam_name)

    # 2. Compute raw dimension values
    # Default fallbacks
    explicit_coding = model.get("coding")
    base_coding = (float(explicit_coding) * 100.0) if explicit_coding is not None else (70.0 if identity.is_coder else 50.0)
    raw_coding = _weighted_avg(coding_scores, base_coding)

    explicit_reasoning = model.get("reasoning")
    base_reasoning = (float(explicit_reasoning) * 100.0) if explicit_reasoning is not None else 50.0
    if identity.is_thinking or model.get("supports_reasoning"):
        base_reasoning = max(base_reasoning, 85.0)
    raw_reasoning = _weighted_avg(reasoning_scores, base_reasoning)

    raw_math = _weighted_avg(math_scores, (raw_reasoning * 0.7 + raw_coding * 0.3))

    # Fast Routine: inversely proportional to latency / TTFT ms
    # Support direct fast_routine override if passed
    explicit_fr = model.get("fast_routine")
    if explicit_fr is not None:
        raw_fast_routine = float(explicit_fr) * 100.0
    else:
        ttft_ms = float(model.get("latency_ttft_ms") or model.get("expected_latency_ms") or 500.0)
        raw_fast_routine = 10000.0 / max(20.0, ttft_ms)

    # Long Context: weighted by benchmark-verified retention fraction (RULER / NoLiMa cliffs)
    from .registry import get_long_context_retention

    cw = float(model.get("context_window") or model.get("context_length") or 8192)
    prov = str(model.get("provider") or "").lower().strip()
    ep = str(model.get("endpoint_model") or model.get("model_id") or "").lower().strip()
    retention = get_long_context_retention(prov, ep, int(cw))
    effective_cw = max(1024.0, cw * retention)
    raw_long_context = math.log2(effective_cw)

    # Agentic Tool Use: strictly decoupled from coding, gated by supports_tools
    supports_tools = bool(model.get("supports_tools", False))
    if not supports_tools:
        raw_tool_use = 0.0
    else:
        raw_tool_use = _weighted_avg(tool_scores, 70.0 if identity.family in KNOWN_FAMILIES else 50.0)

    # Creative Writing
    raw_writing = _weighted_avg(writing_scores, 50.0)

    # Architecture Synthesis: composite multi-step blend
    raw_quality = _weighted_avg(quality_scores, (raw_coding + raw_reasoning) / 2.0)
    raw_arch = 0.4 * raw_coding + 0.4 * raw_reasoning + 0.2 * raw_quality

    raw_dimensions: Dict[str, float] = {
        "coding": raw_coding,
        "deep_reasoning": raw_reasoning,
        "math_logic": raw_math,
        "fast_routine": raw_fast_routine,
        "architecture_synthesis": raw_arch,
        "long_context": raw_long_context,
        "agentic_tool_use": raw_tool_use,
        "creative_writing": raw_writing,
    }

    return raw_dimensions, verified_sources, confidence, rationale, citations


def compute_capability_profiles(
    models: List[Dict[str, Any]],
    all_benchmarks: Optional[List[Any]] = None,
    now: Optional[float] = None,
    kappa: float = KAPPA_DEFAULT,
) -> List[CapabilityProfile]:
    """Computes full capability profiles with empirical-CDF percentiles and Pareto frontiers."""
    if now is None:
        now = time.time()

    if all_benchmarks is None:
        try:
            from .benchmarks_sync import load_all_benchmark_records
            all_benchmarks = load_all_benchmark_records()
        except Exception:
            all_benchmarks = []

    # 1. Compute raw values for all models
    raw_results = []
    for m in models:
        raw_dims, sources, conf, rat, cits = compute_model_capability_raw(m, benchmarks=all_benchmarks, now=now)
        raw_results.append({
            "model": m,
            "raw_dims": raw_dims,
            "sources": sources,
            "confidence": conf,
            "rationale": rat,
            "citations": cits,
        })

    n_models = len(models)

    # 2. Empirical CDF Percentile Normalization across models
    normalized_profiles: List[CapabilityProfile] = []
    for item in raw_results:
        m = item["model"]
        raw_dims = item["raw_dims"]
        norm_dims: Dict[str, float] = {}

        for dim in CAPABILITY_DIMENSIONS:
            if dim == "agentic_tool_use" and not bool(m.get("supports_tools", False)):
                norm_dims[dim] = 0.0
                continue

            val = raw_dims[dim]
            all_vals = [res["raw_dims"][dim] for res in raw_results]

            min_v = min(all_vals)
            max_v = max(all_vals)

            if n_models <= 1 or min_v == max_v:
                norm_dims[dim] = 1.0 if val > 0 else 0.5
            else:
                # Empirical CDF: proportion of values <= val
                count_le = sum(1 for v in all_vals if v <= val)
                norm_dims[dim] = round(count_le / float(n_models), 4)

        role = suggest_role(norm_dims, model_info=m)
        model_key = str(m.get("model_id") or m.get("endpoint_model") or "").strip()

        profile = CapabilityProfile(
            model_key=model_key,
            capabilities=norm_dims,
            suggested_role=role,
            routing_rationale=item["rationale"],
            benchmark_confidence=item["confidence"],
            benchmark_sources=item["sources"],
            pareto_status="unranked",
            dominated_by=None,
            updated_at=now,
        )
        normalized_profiles.append(profile)

    # 3. Calculate Pareto Frontiers
    calculate_pareto_frontiers(models, normalized_profiles, kappa=kappa)

    return normalized_profiles


def calculate_pareto_frontiers(
    models: List[Dict[str, Any]],
    profiles: List[CapabilityProfile],
    kappa: float = KAPPA_DEFAULT,
) -> None:
    """Calculates separate free vs paid Pareto frontiers, tags optimal/dominated/excluded."""
    prof_by_key = {p.model_key: p for p in profiles}

    free_pool: List[Tuple[Dict[str, Any], CapabilityProfile, float, float]] = []
    paid_pool: List[Tuple[Dict[str, Any], CapabilityProfile, float, float]] = []

    for m, p in zip(models, profiles):
        m_id = str(m.get("model_id") or m.get("endpoint_model") or "").strip()
        is_meta = (
            bool(m.get("is_meta_router"))
            or bool(m.get("pricing_dynamic"))
            or m_id == "openrouter/auto"
            or m.get("input_price_per_mtok") == -1
            or m.get("output_price_per_mtok") == -1
        )

        if is_meta:
            p.pareto_status = "excluded"
            p.dominated_by = None
            continue

        # Effective Quality Q
        explicit_q = m.get("quality")
        comp_cap = sum(p.capabilities.values()) / max(1, len(p.capabilities))
        q = float(explicit_q) if explicit_q is not None else comp_cap

        # Latency / TTFT
        ttft_ms = float(m.get("expected_latency_ms") or m.get("latency_ttft_ms") or 400.0)
        ttft_sec = ttft_ms / 1000.0

        p_in = m.get("input_price_per_mtok")
        p_out = m.get("output_price_per_mtok")
        is_free = bool(m.get("is_free")) or (p_in == 0.0 and p_out == 0.0) or (m.get("provider") == "local")

        if is_free:
            c_eff = kappa * ttft_sec
            free_pool.append((m, p, q, c_eff))
        else:
            cost_in = float(p_in or 0.0)
            cost_out = float(p_out or 0.0)
            c_blend = 0.75 * cost_in + 0.25 * cost_out
            c_eff = c_blend + kappa * ttft_sec
            paid_pool.append((m, p, q, c_eff))

    # Evaluate dominance within a pool
    for pool in (free_pool, paid_pool):
        for i, (m_i, p_i, q_i, c_i) in enumerate(pool):
            dominators: List[Tuple[str, float]] = []  # (dominator_key, dominator_q)
            for j, (m_j, p_j, q_j, c_j) in enumerate(pool):
                if i == j:
                    continue
                # Model j dominates Model i if Q_j >= Q_i and C_j <= C_i with at least one strict
                if (q_j >= q_i and c_j < c_i) or (q_j > q_i and c_j <= c_i):
                    dominators.append((p_j.model_key, q_j))

            if dominators:
                p_i.pareto_status = "dominated"
                # Pick the dominator with highest quality
                dominators.sort(key=lambda d: d[1], reverse=True)
                p_i.dominated_by = dominators[0][0]
            else:
                p_i.pareto_status = "optimal"
                p_i.dominated_by = None


def evaluate_model_context_criteria(model: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates advertised context window vs verified benchmark-safe retention window."""
    from .registry import get_long_context_retention

    provider = str(model.get("provider") or "").lower().strip()
    endpoint = str(model.get("endpoint_model") or model.get("model_id") or "").strip()
    advertised = int(model.get("context_window") or model.get("context_length") or 131072)
    retention = get_long_context_retention(provider, endpoint, advertised)
    safe_win = advertised if advertised <= 4096 else max(4096, min(advertised, int(advertised * retention)))
    needs_switch = retention < 0.50 and advertised >= 65536
    warning = None
    if needs_switch:
        warning = (
            f"Advertised {advertised:,} tokens, but long-context retention drops sharply above "
            f"{safe_win:,} tokens ({int(retention * 100)}%); large inputs auto-switch to 200K-1M tiers."
        )
    return {
        "model_id": model.get("model_id") or endpoint,
        "provider": provider,
        "endpoint_model": endpoint,
        "advertised_context_window": advertised,
        "benchmark_safe_context_window": safe_win,
        "long_context_retention": round(retention, 3),
        "needs_auto_switch_for_long_context": needs_switch,
        "warning": warning,
    }


def _canonical_candidate_key(model: Dict[str, Any]) -> str:
    raw_ep = str(model.get("endpoint_model") or model.get("model_id") or "").strip()
    norm = model_matcher.normalize_model_id(raw_ep)
    if norm:
        return f"norm:{norm}"
    prov = str(model.get("provider") or "").strip().lower()
    return f"{prov}:{raw_ep.lower()}"


def suggest_tiers(models: List[Dict[str, Any]], num_tiers: int = 6) -> Dict[str, Any]:
    """Suggests an optimal progressive hierarchy of strictly unique, non-duplicate tiers."""
    if not models or num_tiers <= 0:
        return {"tiers": []}

    # Deduplicate candidates by canonical normalized model identity so aliases/prefixes never collide
    unique_candidates: List[Dict[str, Any]] = []
    best_by_canon: Dict[str, Dict[str, Any]] = {}
    ordered_keys: List[str] = []
    for m in models:
        raw_id = str(m.get("model_id") or m.get("endpoint_model") or "").strip()
        if not raw_id:
            continue
        ckey = _canonical_candidate_key(m)
        if ckey not in best_by_canon:
            best_by_canon[ckey] = dict(m)
            ordered_keys.append(ckey)
        else:
            # Prefer direct provider specs over OpenRouter proxy aliases if both exist
            cur_prov = str(best_by_canon[ckey].get("provider") or "").lower()
            new_prov = str(m.get("provider") or "").lower()
            if cur_prov in ("", "openrouter") and new_prov not in ("", "openrouter"):
                best_by_canon[ckey] = dict(m)

    for ckey in ordered_keys:
        unique_candidates.append(best_by_canon[ckey])

    if not unique_candidates:
        return {"tiers": []}

    # Ensure profiles exist for candidates
    profiles = compute_capability_profiles(unique_candidates)
    prof_map = {p.model_key: p for p in profiles}

    for c in unique_candidates:
        k = str(c.get("model_id") or c.get("endpoint_model") or "").strip()
        p = prof_map.get(k)
        if p:
            c["capabilities"] = p.capabilities
            c["suggested_role"] = p.suggested_role
            c["routing_rationale"] = p.routing_rationale
            c["benchmark_confidence"] = p.benchmark_confidence
            c["pareto_status"] = p.pareto_status

    # S1 for fast routine: high fast_routine, low latency
    def _score_routine(m: Dict[str, Any]) -> float:
        fr = m.get("fast_routine") or m.get("capabilities", {}).get("fast_routine", 0.5)
        lat = float(m.get("expected_latency_ms") or 500.0)
        return float(fr) * 1.5 - (lat / 1000.0)

    # S_N for frontier: high composite capability, top reasoning, coding, and long_context
    def _score_frontier(m: Dict[str, Any]) -> float:
        caps = m.get("capabilities", {})
        comp = sum(caps.values()) / max(1, len(caps))
        reas = caps.get("deep_reasoning", 0.5)
        code = caps.get("coding", 0.5)
        lctx = caps.get("long_context", 0.5)
        qual = float(m.get("quality") or comp)
        return 0.35 * qual + 0.25 * reas + 0.25 * code + 0.15 * lctx

    selected: List[Dict[str, Any]] = []
    target_count = min(num_tiers, len(unique_candidates))

    if target_count <= 2 or len(unique_candidates) <= target_count:
        # Never pad with duplicates! Cap at unique_candidates length ordered progressively
        unique_candidates.sort(key=_score_frontier)
        selected = unique_candidates[:target_count]
    else:
        # Tier 1: Best fast routine
        unique_candidates.sort(key=_score_routine, reverse=True)
        tier_1 = unique_candidates.pop(0)
        selected.append(tier_1)

        # Tier N: Best frontier (with strong context capability prioritized)
        unique_candidates.sort(key=_score_frontier, reverse=True)
        tier_n = unique_candidates.pop(0)

        num_intermediate = target_count - 2
        intermediate: List[Dict[str, Any]] = []
        if num_intermediate > 0 and unique_candidates:
            unique_candidates.sort(key=_score_frontier)
            step = len(unique_candidates) / float(num_intermediate + 1)
            for i in range(1, num_intermediate + 1):
                if not unique_candidates:
                    break
                idx = min(int(round(i * step)) - 1, len(unique_candidates) - 1)
                idx = max(0, idx)
                intermediate.append(unique_candidates.pop(idx))

        selected.extend(intermediate)
        selected.append(tier_n)

    # Build output payload guaranteeing unique underlying endpoints
    result_tiers: List[Dict[str, Any]] = []
    emitted_canon: Set[str] = set()
    for i, m in enumerate(selected, start=1):
        ckey = _canonical_candidate_key(m)
        if ckey in emitted_canon:
            continue
        emitted_canon.add(ckey)
        raw_id = str(m.get("model_id") or m.get("endpoint_model") or "").strip()
        provider = m.get("provider")
        if not provider and "/" in raw_id:
            provider = raw_id.split("/", 1)[0]
        endpoint_model = m.get("endpoint_model") or raw_id

        result_tiers.append({
            "tier_id": f"tier_{i}",
            "tier_order": i,
            "provider": provider or "openrouter",
            "endpoint_model": endpoint_model,
            "display_label": f"Tier {i}",
            "specialty_focus": m.get("specialty_focus", "auto"),
            "suggested_role": m.get("suggested_role"),
            "routing_rationale": m.get("routing_rationale"),
            "confidence": m.get("benchmark_confidence") or m.get("confidence", "low"),
        })

    return {"tiers": result_tiers}


# ---------------------------------------------------------------------------
# Database Persistence Operations
# ---------------------------------------------------------------------------
def save_capability_profile(profile: CapabilityProfile | Dict[str, Any]) -> None:
    """Inserts or updates a model capability profile in SQLite."""
    tracker = _get_active_tracker()
    if isinstance(profile, CapabilityProfile):
        p_dict = profile.to_dict()
    else:
        p_dict = dict(profile)

    now = float(p_dict.get("updated_at") or time.time())
    with tracker._lock, tracker._connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO model_capabilities
            (model_key, capabilities_json, suggested_role, routing_rationale,
             benchmark_confidence, benchmark_sources_json, pareto_status, dominated_by, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                p_dict["model_key"],
                json.dumps(p_dict["capabilities"]),
                p_dict["suggested_role"],
                p_dict["routing_rationale"],
                p_dict["benchmark_confidence"],
                json.dumps(p_dict.get("benchmark_sources", [])),
                p_dict.get("pareto_status", "unranked"),
                p_dict.get("dominated_by"),
                now,
            ),
        )
        conn.commit()


def get_capability_profile(model_key: str) -> Optional[Dict[str, Any]]:
    """Retrieves capability profile by model_key or normalized equivalent."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        row = conn.execute(
            "SELECT * FROM model_capabilities WHERE model_key = ?",
            (model_key,),
        ).fetchone()
        if not row:
            norm_key = model_matcher.normalize_model_id(model_key)
            row = conn.execute(
                "SELECT * FROM model_capabilities WHERE model_key = ?",
                (norm_key,),
            ).fetchone()
        if not row:
            return None
        r = dict(row)
        try:
            r["capabilities"] = json.loads(r["capabilities_json"])
        except Exception:
            r["capabilities"] = {}
        try:
            r["benchmark_sources"] = json.loads(r["benchmark_sources_json"])
        except Exception:
            r["benchmark_sources"] = []
        return r


def list_all_capability_profiles() -> List[Dict[str, Any]]:
    """Lists all stored capability profiles."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        rows = conn.execute("SELECT * FROM model_capabilities").fetchall()
        result = []
        for row in rows:
            r = dict(row)
            try:
                r["capabilities"] = json.loads(r["capabilities_json"])
            except Exception:
                r["capabilities"] = {}
            try:
                r["benchmark_sources"] = json.loads(r["benchmark_sources_json"])
            except Exception:
                r["benchmark_sources"] = []
            result.append(r)
        return result


def recompute_all_profiles() -> List[Dict[str, Any]]:
    """Recomputes capability profiles for all known models and persists them."""
    tracker = _get_active_tracker()
    candidate_models: List[Dict[str, Any]] = []

    # 1. From tier_definitions
    with tracker._lock, tracker._connect() as conn:
        tier_rows = conn.execute("SELECT * FROM tier_definitions").fetchall()
        for r in tier_rows:
            candidate_models.append(dict(r))

    # 2. From external_model_catalog
    try:
        from .openrouter_catalog import load_catalog_from_db
        cat_models, _ = load_catalog_from_db()
        candidate_models.extend(cat_models)
    except Exception:
        pass

    if not candidate_models:
        return []

    profiles = compute_capability_profiles(candidate_models)
    for p in profiles:
        save_capability_profile(p)

    return [p.to_dict() for p in profiles]
