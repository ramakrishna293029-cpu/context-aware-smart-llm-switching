"""Canonical Model-ID Normalizer & Guarded Matcher (ContextRoute Task 3.1).

Provides:
- Deterministic decomposition of LLM identifiers across OpenRouter, Gemini, Groq, Ollama, HuggingFace, etc.
- Collision guards strictly enforcing zero fabricated matches across parameter counts, size tiers,
  thinking mode, coder specialization, distill lineage, family, and versions.
- Multi-stage matching pipeline (exact ID -> HuggingFace ID -> canonical slug -> normalized key -> guarded fuzzy).
- Full provenance payloads for telemetry and auditability.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ModelIdentity:
    raw_id: str
    provider_prefix: str
    family: str
    version: str
    variant: str
    size_tier: Optional[str]
    params_b: Optional[float]
    moe_tag: Optional[str]
    is_thinking: bool
    is_coder: bool
    is_vision: bool
    is_distill: bool
    is_free: bool
    quant_tag: Optional[str]
    normalized_key: str
    tokens: tuple[str, ...]


@dataclass
class MatchResult:
    matched: bool
    target_id: str
    candidate_id: Optional[str]
    source: Optional[str]
    match_stage: str  # "exact_id" | "hugging_face_id" | "canonical_slug" | "normalized_key" | "guarded_fuzzy" | "unmatched"
    confidence: float  # 0.0 .. 1.0
    rejection_reason: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)


# Known size tiers (in priority order: compound tiers must be evaluated before simple tiers)
_SIZE_TIERS = (
    "flash-lite",
    "flash",
    "pro",
    "ultra",
    "nano",
    "mini",
    "micro",
    "lite",
    "plus",
    "large",
    "medium",
    "small",
    "heavy",
    "max",
    "turbo",
    "haiku",
    "sonnet",
    "opus",
)

# Known router providers / schemes
_ROUTER_PROVIDERS = ("openrouter", "gemini", "groq", "ollama")


# Multi-size families where models must explicitly specify parameter sizes to match
_MULTI_SIZE_FAMILIES = {"llama", "qwen", "gemma", "phi", "mistral", "mixtral"}


def _extract_quant_tag(text: str) -> Tuple[Optional[str], str]:
    """Extract and strip quantization tags (e.g. q4_K_M, fp8, fp16, int4, awq)."""
    m = re.search(
        r"[:\-_](q4(?:_[a-z0-9_]+)?|q8(?:_[a-z0-9_]+)?|fp8|fp16|bf16|int4|int8|awq|gptq)(?:$|[:\-_])",
        text,
        re.IGNORECASE,
    )
    if not m:
        return None, text

    raw_tag = m.group(1).lower()
    tag: Optional[str] = None
    if raw_tag.startswith("q4"):
        tag = "q4"
    elif raw_tag.startswith("q8"):
        tag = "q8"
    elif raw_tag.startswith("fp8"):
        tag = "fp8"
    elif raw_tag.startswith("fp16"):
        tag = "fp16"
    elif raw_tag.startswith("bf16"):
        tag = "bf16"
    elif raw_tag.startswith("int4"):
        tag = "int4"
    elif raw_tag.startswith("int8"):
        tag = "int8"
    elif raw_tag.startswith("awq"):
        tag = "awq"
    elif raw_tag.startswith("gptq"):
        tag = "gptq"

    cleaned = text[: m.start()] + text[m.end() - (1 if m.group(0).endswith(("-", "_", ":")) else 0) :]
    return tag, cleaned


def _extract_snapshot_date(text: str) -> str:
    """Strip snapshot dates like -2024-11-20, -20241120, -0324, -2411, -0613, -0106."""
    cleaned = re.sub(
        r"[-_](20\d{2}-\d{2}-\d{2}|20\d{6}|0[1-9]\d{2}|[12]\d{3})(?:$|[-_:])",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return cleaned


def _extract_moe_and_params(text: str) -> Tuple[Optional[str], Optional[float]]:
    """Extract MoE expert count and parameter count in billions."""
    # 1. MoE pattern (e.g. 8x7b, 8x22b)
    moe_match = re.search(r"(?:^|[-_\s/:])(\d+)x(\d+(?:\.\d+)?)b(?:$|[-_\s/:])", text, re.IGNORECASE)
    if moe_match:
        experts = int(moe_match.group(1))
        per_expert = float(moe_match.group(2))
        tag = f"{experts}x{int(per_expert) if per_expert.is_integer() else per_expert}b"
        total_params = float(experts * per_expert)
        return tag, total_params

    # 2. Check active MoE tag like a3b / a22b
    active_match = re.search(r"[-_](a\d+b)(?:$|[-_:])", text, re.IGNORECASE)
    moe_tag = active_match.group(1).lower() if active_match else None

    # 3. Dense parameter count (e.g. 8b, 70b, 120b, 3.2b, 405b)
    param_match = re.search(r"(?:^|[-_\s/:])(\d+(?:\.\d+)?)b(?:$|[-_\s/:])", text, re.IGNORECASE)
    if param_match:
        params = float(param_match.group(1))
        return moe_tag, params

    return moe_tag, None


def _extract_family(text: str) -> str:
    """Canonicalize model family."""
    t = text.lower()
    if "hermes" in t:
        return "hermes"
    if "openchat" in t:
        return "openchat"
    if "mixtral" in t:
        # Mixtral belongs to mistral family architecture
        return "mistral"
    if "mistral" in t:
        return "mistral"
    if "command" in t:
        return "command"
    if "deepseek" in t:
        return "deepseek"
    if "claude" in t:
        return "claude"
    if "gemini" in t:
        return "gemini"
    if "gemma" in t:
        return "gemma"
    if "qwen" in t:
        return "qwen"
    if "llama" in t:
        return "llama"
    if "grok" in t:
        return "grok"
    if "phi" in t:
        return "phi"
    if re.search(r"(?:^|[-_:\s/])o1(?:$|[-_:\s/])", t):
        return "o1"
    if re.search(r"(?:^|[-_:\s/])o3(?:$|[-_:\s/])", t):
        return "o3"
    if re.search(r"(?:^|[-_:\s/])o4(?:$|[-_:\s/])", t):
        return "o4"
    if "gpt" in t:
        return "gpt"

    # Fallback to first alphanumeric token
    fallback = re.search(r"[a-z0-9]+", t)
    return fallback.group(0) if fallback else ""


def _extract_size_tier(text: str) -> Optional[str]:
    """Extract size tier enforcing compound-first order."""
    t = text.lower()
    for st in _SIZE_TIERS:
        pattern = rf"(?:^|[-_\s/:])({re.escape(st)})(?:$|[-_\s/:])"
        if re.search(pattern, t):
            return st
    return None


def _extract_variant(text: str, size_tier: Optional[str]) -> str:
    """Extract model variant (sonnet, opus, haiku, distill, oss, chat, instruct, math)."""
    t = text.lower()
    if "sonnet" in t:
        return "sonnet"
    if "haiku" in t:
        return "haiku"
    if "opus" in t:
        return "opus"
    if "distill" in t:
        return "distill"
    if re.search(r"(?:^|[-_\s/:])oss(?:$|[-_\s/:])", t):
        return "oss"
    if re.search(r"(?:^|[-_\s/:])chat(?:$|[-_\s/:])", t):
        return "chat"
    if re.search(r"(?:^|[-_\s/:])(?:instruct|it)(?:$|[-_\s/:])", t):
        return "instruct"
    if re.search(r"(?:^|[-_\s/:])math(?:$|[-_\s/:])", t):
        return "math"
    return ""


def _extract_version(text: str, family: str) -> str:
    """Extract canonical major/minor version."""
    t = text.lower()

    if family == "deepseek":
        if re.search(r"(?:^|[-_:\s/])r1(?:$|[-_:\s/])", t):
            return "r1"
        if re.search(r"(?:^|[-_:\s/])v3(?:$|[-_:\s/])", t):
            return "v3"
        if re.search(r"(?:^|[-_:\s/])v2\.5(?:$|[-_:\s/])", t):
            return "v2.5"

    if family == "gpt":
        if re.search(r"gpt-4o(?:$|[-_:\s/])", t):
            return "4o"

    # Match explicit v-version (e.g. v0.3, v3)
    v_match = re.search(r"(?:^|[-_:\s/])v(\d+(?:\.\d+)?)(?:$|[-_:\s/])", t)
    if v_match:
        return f"v{v_match.group(1)}"

    # Match decimal versions like 3.5, 2.5, 3.8, 3.1, 2.0
    dec_match = re.search(r"(?:^|[-_:\s/a-z])(\d+\.\d+)(?:$|[-_:\s/a-z])", t)
    if dec_match:
        return dec_match.group(1)

    # Match hyphenated/underscored decimal versions like llama-3-3, claude-3-5, gemini-2-5 (excluding parameter counts like 8b, 70b)
    hyphen_match = re.search(
        r"(?:llama|claude|gemini|qwen|gpt)[-_:]?(\d+)[-_](\d+)(?![bB]\b|[bB][-_:\s/])(?:$|[-_:\s/a-z])", t
    )
    if hyphen_match:
        return f"{hyphen_match.group(1)}.{hyphen_match.group(2)}"

    # Match single digit versions (e.g. claude-3, gemma-2, gemini-2, qwen-2, gpt-4) excluding parameter counts
    int_match = re.search(
        r"(?:claude|gemma|gemini|qwen|gpt|mistral|llama)[-_:]?([1-9])(?:$|[-_:\s/])(?![bB]\b|[bB][-_:\s/])", t
    )
    if int_match:
        return int_match.group(1)

    return ""


def parse_model_id(raw_id: str, name: Optional[str] = None) -> ModelIdentity:
    """Parse raw model identifier into a canonical ModelIdentity."""
    raw = (raw_id or "").strip()
    name_clean = (name or "").strip()
    text_to_parse = raw or name_clean
    combined_text = f"{raw} {name_clean}".strip()

    # 1. Provider prefix
    provider_prefix = ""
    s_working = text_to_parse
    colon_match = re.match(r"^([a-z0-9_-]+):", s_working, re.IGNORECASE)
    if colon_match:
        candidate_prefix = colon_match.group(1).lower()
        if candidate_prefix in _ROUTER_PROVIDERS:
            provider_prefix = candidate_prefix
            s_working = s_working[len(colon_match.group(0)) :].strip()

    if not provider_prefix and "/" in s_working:
        slash_prefix = s_working.split("/", 1)[0].lower()
        if slash_prefix in ("anthropic", "openrouter", "gemini", "groq"):
            provider_prefix = slash_prefix
        s_working = s_working.split("/", 1)[1].strip()

    # 2. Free tier flag
    is_free = bool(re.search(r"[:\-_]free(?:\b|$)", combined_text, re.IGNORECASE))
    s_working = re.sub(r"[:\-_]free(?:\b|$)", "", s_working, flags=re.IGNORECASE).strip("-_: ")

    # 3. Thinking mode flag
    is_thinking = bool(
        re.search(r"[:\-_]thinking(?:\b|$)", combined_text, re.IGNORECASE)
        or re.search(r"\b(reasoner|thinking)\b", combined_text, re.IGNORECASE)
        or ("deepseek" in combined_text.lower() and re.search(r"(?:^|[-_:\s/])r1(?:$|[-_:\s/])", combined_text.lower()))
    )
    s_working = re.sub(r"[:\-_]thinking(?:\b|$)", "", s_working, flags=re.IGNORECASE).strip("-_: ")

    # 4. Quant tag
    quant_tag, s_working = _extract_quant_tag(s_working)

    # 5. Snapshot date
    s_working = _extract_snapshot_date(s_working)

    # 6. MoE tag & parameter count
    moe_tag, params_b = _extract_moe_and_params(s_working)
    if params_b is None and name_clean:
        _, name_params = _extract_moe_and_params(name_clean)
        if name_params is not None:
            params_b = name_params
    if moe_tag is None and name_clean:
        name_moe, _ = _extract_moe_and_params(name_clean)
        if name_moe is not None:
            moe_tag = name_moe

    # 7. Specialization flags
    is_coder = bool(
        re.search(r"\b(coder|code)\b|[-_:]code[-_:]|[-_:]coder[-_:]|[-_:]coder$|[-_:]code$", combined_text, re.IGNORECASE)
    )
    is_vision = bool(
        re.search(r"\b(vision|vl)\b|[-_:]vision[-_:]|[-_:]vl[-_:]|[-_:]vision$|[-_:]vl$", combined_text, re.IGNORECASE)
    )
    is_distill = bool(
        re.search(r"\b(distill|distilled)\b|[-_:]distill[-_:]|[-_:]distill$", combined_text, re.IGNORECASE)
    )

    # 8. Size tier
    size_tier = _extract_size_tier(s_working) or (
        _extract_size_tier(name_clean) if name_clean else None
    )

    # 9. Variant
    variant = _extract_variant(s_working, size_tier)
    if not variant and name_clean:
        variant = _extract_variant(name_clean, size_tier)

    # 10. Family
    family = _extract_family(s_working)
    if not family and name_clean:
        family = _extract_family(name_clean)

    # 11. Version
    version = _extract_version(s_working, family)
    if not version and name_clean:
        version = _extract_version(name_clean, family)

    # 12. Build tokens and canonical normalized key
    token_list: List[str] = []
    if family:
        token_list.append(family)

    if version:
        token_list.append(version)

    if is_coder and "coder" not in token_list:
        token_list.append("coder")

    if is_distill and "distill" not in token_list:
        token_list.append("distill")

    if variant == "oss" and "oss" not in token_list:
        token_list.append("oss")

    if moe_tag:
        token_list.append(moe_tag)
    elif params_b is not None:
        p_str = f"{int(params_b)}b" if params_b.is_integer() else f"{params_b}b"
        token_list.append(p_str)

    if size_tier and size_tier not in token_list and size_tier != variant:
        token_list.append(size_tier)

    if variant and variant != "oss" and variant not in token_list:
        token_list.append(variant)

    if is_vision and "vision" not in token_list:
        token_list.append("vision")

    tokens = tuple(token_list)
    normalized_key = "-".join(tokens) if tokens else raw.lower()

    return ModelIdentity(
        raw_id=raw,
        provider_prefix=provider_prefix,
        family=family,
        version=version,
        variant=variant,
        size_tier=size_tier,
        params_b=params_b,
        moe_tag=moe_tag,
        is_thinking=is_thinking,
        is_coder=is_coder,
        is_vision=is_vision,
        is_distill=is_distill,
        is_free=is_free,
        quant_tag=quant_tag,
        normalized_key=normalized_key,
        tokens=tokens,
    )


def normalize_model_id(raw_id: str) -> str:
    """Return canonical normalized key for a model ID string."""
    return parse_model_id(raw_id).normalized_key


def is_compatible_match(a: ModelIdentity, b: ModelIdentity) -> Tuple[bool, Optional[str]]:
    """Enforce strict collision guards across models.

    Guards:
    1. Family mismatch
    2. Version mismatch
    3. Parameter count / MoE tag mismatch
    4. Size tier mismatch
    5. Thinking mode mismatch
    6. Coder specialization mismatch
    7. Vision specialization mismatch
    8. Distill lineage mismatch
    """
    # 1. Family mismatch
    if a.family and b.family and a.family != b.family:
        return False, f"Family mismatch: '{a.family}' != '{b.family}'"

    # 2. Version mismatch
    if a.version and b.version and a.version != b.version:
        return False, f"Version mismatch: '{a.version}' != '{b.version}'"

    # 3. MoE tag mismatch
    if (a.moe_tag is not None or b.moe_tag is not None) and a.moe_tag != b.moe_tag:
        return False, f"MoE tag mismatch: '{a.moe_tag}' != '{b.moe_tag}'"

    # 3. Parameter count mismatch (tolerance <= 0.5B)
    if a.params_b is not None and b.params_b is not None:
        if abs(a.params_b - b.params_b) > 0.5:
            return False, f"Parameter count mismatch: {a.params_b:.1f}B != {b.params_b:.1f}B"
    elif (a.params_b is not None) != (b.params_b is not None):
        if a.family in _MULTI_SIZE_FAMILIES or b.family in _MULTI_SIZE_FAMILIES:
            spec_size = a.params_b if a.params_b is not None else b.params_b
            fam = a.family or b.family
            return (
                False,
                f"Parameter count mismatch: '{fam}' model with size {spec_size:.1f}B cannot match parameterless model",
            )

    # 4. Size tier mismatch
    if (a.size_tier is not None or b.size_tier is not None) and a.size_tier != b.size_tier:
        return False, f"Size tier mismatch: '{a.size_tier}' != '{b.size_tier}'"

    # 5. Thinking mode mismatch
    if a.is_thinking != b.is_thinking:
        return False, f"Thinking mode mismatch: {a.is_thinking} != {b.is_thinking}"

    # 6. Coder specialization mismatch
    if a.is_coder != b.is_coder:
        return False, f"Coder specialization mismatch: {a.is_coder} != {b.is_coder}"

    # 7. Vision specialization mismatch
    if a.is_vision != b.is_vision:
        return False, f"Vision specialization mismatch: {a.is_vision} != {b.is_vision}"

    # 8. Distill lineage mismatch
    if a.is_distill != b.is_distill:
        return False, f"Distill mismatch: {a.is_distill} != {b.is_distill}"

    return True, None


def match_pair(target: Dict[str, Any], candidate: Dict[str, Any]) -> MatchResult:
    """Execute 4-stage matching pipeline between target and candidate models."""
    target_id = str(target.get("id") or target.get("model_id") or target.get("external_id") or "").strip()
    candidate_id = str(candidate.get("id") or candidate.get("model_id") or candidate.get("external_id") or "").strip()
    source = candidate.get("source") or candidate.get("provider")

    target_name = (target.get("name") or "").strip()
    candidate_name = (candidate.get("name") or "").strip()

    target_slug = str(target.get("canonical_slug") or "").strip()
    cand_slug = str(candidate.get("canonical_slug") or "").strip()

    target_hf = str(target.get("hugging_face_id") or "").strip()
    cand_hf = str(candidate.get("hugging_face_id") or "").strip()

    target_ext = str(target.get("external_id") or "").strip()
    cand_ext = str(candidate.get("external_id") or "").strip()

    # Guard 0: Reject empty or degenerate inputs immediately
    has_target = bool(target_id or target_name or target_slug or target_hf or target_ext)
    has_cand = bool(candidate_id or candidate_name or cand_slug or cand_hf or cand_ext)
    if not has_target or not has_cand:
        return MatchResult(
            matched=False,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="unmatched",
            confidence=0.0,
            rejection_reason="Empty identifier for target or candidate",
            provenance={
                "matched_by": "unmatched",
                "source": source,
                "external_id": cand_ext or candidate_id or None,
                "target_key": "",
                "candidate_key": "",
                "confidence": 0.0,
            },
        )

    target_full_name = f"{target_name} {target_hf}".strip() or None
    cand_full_name = f"{candidate_name} {cand_hf}".strip() or None

    target_ident = parse_model_id(target_id, target_full_name)
    cand_ident = parse_model_id(candidate_id, cand_full_name)

    # Stage 1: Exact ID match
    raw_t = target_id.lower()
    raw_c = candidate_id.lower()
    exact_matched = False
    if raw_t and raw_c and raw_t == raw_c:
        exact_matched = True
    elif raw_t and cand_ext and raw_t == cand_ext.lower():
        exact_matched = True
    elif target_ext and raw_c and target_ext.lower() == raw_c:
        exact_matched = True

    if exact_matched:
        compat, reason = is_compatible_match(target_ident, cand_ident)
        if compat:
            return MatchResult(
                matched=True,
                target_id=target_id,
                candidate_id=candidate_id or None,
                source=source,
                match_stage="exact_id",
                confidence=1.0,
                rejection_reason=None,
                provenance={
                    "matched_by": "exact_id",
                    "source": source,
                    "external_id": cand_ext or candidate_id,
                    "target_key": target_ident.normalized_key,
                    "candidate_key": cand_ident.normalized_key,
                    "confidence": 1.0,
                },
            )
        return MatchResult(
            matched=False,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="unmatched",
            confidence=0.0,
            rejection_reason=reason,
            provenance={
                "matched_by": "unmatched",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": 0.0,
            },
        )

    # Stage 1 (cont): Hugging Face ID match
    target_hf = str(target.get("hugging_face_id") or "").strip().lower()
    cand_hf = str(candidate.get("hugging_face_id") or "").strip().lower()
    if target_hf and cand_hf and target_hf == cand_hf:
        compat, reason = is_compatible_match(target_ident, cand_ident)
        if compat:
            return MatchResult(
                matched=True,
                target_id=target_id,
                candidate_id=candidate_id or None,
                source=source,
                match_stage="hugging_face_id",
                confidence=0.98,
                rejection_reason=None,
                provenance={
                    "matched_by": "hugging_face_id",
                    "source": source,
                    "external_id": cand_ext or candidate_id,
                    "target_key": target_ident.normalized_key,
                    "candidate_key": cand_ident.normalized_key,
                    "confidence": 0.98,
                },
            )
        return MatchResult(
            matched=False,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="unmatched",
            confidence=0.0,
            rejection_reason=reason,
            provenance={
                "matched_by": "unmatched",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": 0.0,
            },
        )

    # Verify collision compatibility before proceeding to Stage 2 / Stage 3
    compat, reason = is_compatible_match(target_ident, cand_ident)
    if not compat:
        return MatchResult(
            matched=False,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="unmatched",
            confidence=0.0,
            rejection_reason=reason,
            provenance={
                "matched_by": "unmatched",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": 0.0,
            },
        )

    if not target_ident.normalized_key or not cand_ident.normalized_key:
        return MatchResult(
            matched=False,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="unmatched",
            confidence=0.0,
            rejection_reason="Empty normalized key for target or candidate",
            provenance={
                "matched_by": "unmatched",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": 0.0,
            },
        )

    # Stage 2: Canonical slug match
    target_slug = str(target.get("canonical_slug") or "").strip().lower()
    cand_slug = str(candidate.get("canonical_slug") or "").strip().lower()
    if target_slug and cand_slug and target_slug == cand_slug:
        return MatchResult(
            matched=True,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="canonical_slug",
            confidence=0.95,
            rejection_reason=None,
            provenance={
                "matched_by": "canonical_slug",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": 0.95,
            },
        )

    # Stage 2: Normalized key match
    if (
        target_ident.normalized_key
        and cand_ident.normalized_key
        and target_ident.normalized_key == cand_ident.normalized_key
    ):
        return MatchResult(
            matched=True,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="normalized_key",
            confidence=0.95,
            rejection_reason=None,
            provenance={
                "matched_by": "normalized_key",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": 0.95,
            },
        )

    # Stage 3: Guarded fuzzy match (threshold >= 0.80)
    if (
        not target_ident.normalized_key
        or not cand_ident.normalized_key
        or not target_ident.tokens
        or not cand_ident.tokens
    ):
        return MatchResult(
            matched=False,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="unmatched",
            confidence=0.0,
            rejection_reason="Empty normalized key or tokens for target or candidate",
            provenance={
                "matched_by": "unmatched",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": 0.0,
            },
        )

    seq_ratio = difflib.SequenceMatcher(None, target_ident.normalized_key, cand_ident.normalized_key).ratio()
    tok_t = set(target_ident.tokens)
    tok_c = set(cand_ident.tokens)
    dice_overlap = (2.0 * len(tok_t & tok_c)) / (len(tok_t) + len(tok_c)) if (tok_t and tok_c) else 0.0
    fuzzy_score = round(max(seq_ratio, dice_overlap), 4)

    if fuzzy_score >= 0.80:
        return MatchResult(
            matched=True,
            target_id=target_id,
            candidate_id=candidate_id or None,
            source=source,
            match_stage="guarded_fuzzy",
            confidence=fuzzy_score,
            rejection_reason=None,
            provenance={
                "matched_by": "guarded_fuzzy",
                "source": source,
                "external_id": cand_ext or candidate_id,
                "target_key": target_ident.normalized_key,
                "candidate_key": cand_ident.normalized_key,
                "confidence": fuzzy_score,
            },
        )

    # Stage 4: Unmatched
    return MatchResult(
        matched=False,
        target_id=target_id,
        candidate_id=candidate_id or None,
        source=source,
        match_stage="unmatched",
        confidence=0.0,
        rejection_reason=f"Fuzzy score {fuzzy_score:.2f} below threshold 0.80",
        provenance={
            "matched_by": "unmatched",
            "source": source,
            "external_id": cand_ext or candidate_id,
            "target_key": target_ident.normalized_key,
            "candidate_key": cand_ident.normalized_key,
            "confidence": 0.0,
        },
    )


def match_model_records(target: Dict[str, Any], candidates: List[Dict[str, Any]]) -> List[MatchResult]:
    """Match a target against candidate records and return matches sorted by confidence DESC, source ASC."""
    matched_results: List[MatchResult] = []
    for cand in candidates:
        res = match_pair(target, cand)
        if res.matched:
            matched_results.append(res)
    matched_results.sort(key=lambda r: (-r.confidence, str(r.source or "")))
    return matched_results
