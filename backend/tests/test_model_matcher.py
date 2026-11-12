"""Tests for Canonical Model-ID Normalizer and Guarded Matcher (Task 3.1).

Validates:
1. Normalization across OpenRouter, Gemini, Groq, Ollama/quant tags, and dated snapshots.
2. Strict collision rejections (zero fabricated matches across params, tiers, thinking, coder, distill, family, version).
3. Positive multi-source joins (exact ID, HuggingFace ID, canonical slug, normalized key, guarded fuzzy, display names).
4. Full provenance payloads and multi-candidate ranked matching.
"""

import pytest
from app.model_matcher import (
    ModelIdentity,
    MatchResult,
    parse_model_id,
    normalize_model_id,
    is_compatible_match,
    match_pair,
    match_model_records,
)


# ============================================================================
# 1. Normalization & Parsing Tests
# ============================================================================

def test_parse_openrouter_claude():
    ident = parse_model_id("anthropic/claude-3.5-sonnet")
    assert ident.family == "claude"
    assert ident.version == "3.5"
    assert ident.variant == "sonnet"
    assert ident.size_tier == "sonnet"
    assert ident.provider_prefix == "anthropic"
    assert ident.is_thinking is False
    assert ident.is_coder is False
    assert ident.is_free is False
    assert ident.normalized_key == "claude-3.5-sonnet"


def test_parse_openrouter_free_tier():
    ident = parse_model_id("meta-llama/llama-3.2-3b-instruct:free")
    assert ident.family == "llama"
    assert ident.version == "3.2"
    assert ident.variant == "instruct"
    assert ident.params_b == 3.0
    assert ident.is_free is True
    assert ident.is_thinking is False
    assert ident.normalized_key == "llama-3.2-3b-instruct"


def test_parse_gemini_prefix():
    ident = parse_model_id("gemini:gemini-2.5-flash")
    assert ident.provider_prefix == "gemini"
    assert ident.family == "gemini"
    assert ident.version == "2.5"
    assert ident.size_tier == "flash"
    assert ident.normalized_key == "gemini-2.5-flash"


def test_parse_groq_prefix_gpt_oss():
    ident = parse_model_id("groq:openai/gpt-oss-120b")
    assert ident.provider_prefix == "groq"
    assert ident.family == "gpt"
    assert ident.variant == "oss"
    assert ident.params_b == 120.0
    assert ident.normalized_key == "gpt-oss-120b"


def test_parse_groq_prefix_qwen():
    ident = parse_model_id("groq:qwen/qwen3.8-27b")
    assert ident.provider_prefix == "groq"
    assert ident.family == "qwen"
    assert ident.version == "3.8"
    assert ident.params_b == 27.0
    assert ident.normalized_key == "qwen-3.8-27b"


def test_parse_ollama_quant_tag_q4():
    ident = parse_model_id("qwen2.5-coder:32b-instruct-q4_K_M")
    assert ident.family == "qwen"
    assert ident.version == "2.5"
    assert ident.is_coder is True
    assert ident.params_b == 32.0
    assert ident.quant_tag == "q4"
    assert ident.normalized_key == "qwen-2.5-coder-32b-instruct"


def test_parse_ollama_quant_tag_fp8():
    ident = parse_model_id("llama3.1:8b-fp8")
    assert ident.family == "llama"
    assert ident.version == "3.1"
    assert ident.params_b == 8.0
    assert ident.quant_tag == "fp8"
    assert ident.normalized_key == "llama-3.1-8b"


def test_parse_dated_snapshot_gpt4o():
    ident = parse_model_id("gpt-4o-2024-11-20")
    assert ident.family == "gpt"
    assert ident.version in ("4o", "4")
    assert ident.size_tier is None  # full gpt-4o has no mini/nano tier
    assert ident.normalized_key == "gpt-4o"


def test_parse_dated_snapshot_deepseek():
    ident = parse_model_id("deepseek-chat-v3-0324")
    assert ident.family == "deepseek"
    assert ident.version == "v3"
    assert ident.variant == "chat"
    assert ident.normalized_key in ("deepseek-v3-chat", "deepseek-chat-v3")


def test_parse_moe_mixtral():
    ident = parse_model_id("mistralai/mixtral-8x7b-instruct")
    assert ident.family in ("mixtral", "mistral")
    assert ident.moe_tag == "8x7b"
    assert ident.params_b == 56.0
    assert ident.variant == "instruct"


def test_normalize_model_id_utility():
    assert normalize_model_id("meta-llama/llama-3.2-3b-instruct:free") == "llama-3.2-3b-instruct"
    assert normalize_model_id("gemini:gemini-2.5-flash") == "gemini-2.5-flash"
    assert normalize_model_id("anthropic/claude-3.5-sonnet") == "claude-3.5-sonnet"


# ============================================================================
# 2. Strict Collision Guard Tests (Must reject fabricated matches)
# ============================================================================

@pytest.mark.parametrize(
    "id_a,id_b,expected_fragment",
    [
        # 1. Parameter count mismatch (8b != 70b)
        (
            "meta-llama/llama-3.1-8b-instruct",
            "meta-llama/llama-3.1-70b-instruct",
            "Parameter count mismatch",
        ),
        # 2. Parameter count mismatch (7b != 72b)
        (
            "qwen/qwen-2.5-7b-instruct",
            "qwen/qwen-2.5-72b-instruct",
            "Parameter count mismatch",
        ),
        # 3. Size tier mismatch (flash != pro)
        (
            "google/gemini-2.5-flash",
            "google/gemini-2.5-pro",
            "Size tier mismatch",
        ),
        # 4. Size tier mismatch (flash-lite != flash)
        (
            "google/gemini-3.5-flash-lite",
            "google/gemini-3.5-flash",
            "Size tier mismatch",
        ),
        # 5. Size tier mismatch (mini != full)
        (
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "Size tier mismatch",
        ),
        # 6. Thinking mode mismatch (thinking != non-thinking)
        (
            "anthropic/claude-3.7-sonnet:thinking",
            "anthropic/claude-3.7-sonnet",
            "Thinking mode mismatch",
        ),
        # 7. Coder specialization mismatch (coder != non-coder)
        (
            "qwen/qwen-2.5-coder-32b-instruct",
            "qwen/qwen-2.5-32b-instruct",
            "Coder specialization mismatch",
        ),
        # 8. Distill lineage mismatch (distill != full)
        (
            "deepseek/deepseek-r1-distill-llama-70b",
            "deepseek/deepseek-r1",
            "Distill mismatch",
        ),
        # 9. Major/minor version mismatch (2.0 != 2.5)
        (
            "google/gemini-2.0-flash",
            "google/gemini-2.5-flash",
            "Version mismatch",
        ),
        # 10. Family mismatch (llama != qwen)
        (
            "meta-llama/llama-3.1-8b-instruct",
            "qwen/qwen-2.5-7b-instruct",
            "Family mismatch",
        ),
        # 11. Claude size tier mismatch (haiku != sonnet)
        (
            "anthropic/claude-3.5-haiku",
            "anthropic/claude-3.5-sonnet",
            "Size tier mismatch",
        ),
        # 12. Vision specialization mismatch (vision != base)
        (
            "meta-llama/llama-3.2-11b-vision-instruct",
            "meta-llama/llama-3.2-11b-instruct",
            "Vision specialization mismatch",
        ),
        # 13. DeepSeek reasoning mismatch (r1 vs chat)
        (
            "deepseek/deepseek-r1",
            "deepseek/deepseek-chat",
            "Thinking mode mismatch",
        ),
        # 14. MoE tag mismatch (8x7b vs dense 7b)
        (
            "mistralai/mixtral-8x7b-instruct",
            "mistralai/mistral-7b-instruct",
            "MoE tag mismatch",
        ),
    ],
)
def test_collision_guards_reject(id_a, id_b, expected_fragment):
    ident_a = parse_model_id(id_a)
    ident_b = parse_model_id(id_b)

    compatible, reason = is_compatible_match(ident_a, ident_b)
    assert compatible is False, f"Expected {id_a} and {id_b} to collide/reject, but got compatible=True"
    assert reason is not None
    assert expected_fragment.lower() in reason.lower()

    # match_pair must also return matched=False with the rejection_reason preserved
    result = match_pair({"id": id_a}, {"id": id_b, "source": "test"})
    assert result.matched is False
    assert result.match_stage == "unmatched"
    assert result.confidence == 0.0
    assert result.rejection_reason is not None
    assert expected_fragment.lower() in result.rejection_reason.lower()


# ============================================================================
# 3. Positive Multi-Source Joins & Pipeline Stages
# ============================================================================

def test_stage1_exact_id_match():
    target = {"id": "meta-llama/llama-3.1-70b-instruct"}
    candidate = {
        "id": "meta-llama/llama-3.1-70b-instruct",
        "source": "openrouter",
        "external_id": "meta-llama/llama-3.1-70b-instruct",
    }
    result = match_pair(target, candidate)
    assert result.matched is True
    assert result.match_stage == "exact_id"
    assert result.confidence == 1.0
    assert result.provenance["matched_by"] == "exact_id"
    assert result.provenance["source"] == "openrouter"


def test_stage1_hugging_face_id_match():
    target = {
        "id": "meta-llama/llama-3.3-70b-instruct",
        "hugging_face_id": "meta-llama/Llama-3.3-70B-Instruct",
    }
    candidate = {
        "id": "custom-hf-mirror/my-llama-3-3",
        "hugging_face_id": "meta-llama/Llama-3.3-70B-Instruct",
        "source": "benchmarks",
    }
    result = match_pair(target, candidate)
    assert result.matched is True
    assert result.match_stage == "hugging_face_id"
    assert result.confidence == 0.98
    assert result.provenance["external_id"] == "custom-hf-mirror/my-llama-3-3"


def test_stage2_canonical_slug_match():
    target = {
        "id": "provider-x/internal-model-1",
        "canonical_slug": "anthropic/claude-3.5-sonnet",
    }
    candidate = {
        "id": "provider-y/internal-model-2",
        "canonical_slug": "anthropic/claude-3.5-sonnet",
        "source": "openrouter",
    }
    result = match_pair(target, candidate)
    assert result.matched is True
    assert result.match_stage == "canonical_slug"
    assert result.confidence == 0.95


def test_stage2_normalized_key_free_tier_join():
    target = {"id": "meta-llama/llama-3.2-3b-instruct"}
    candidate = {
        "id": "meta-llama/llama-3.2-3b-instruct:free",
        "source": "openrouter",
    }
    result = match_pair(target, candidate)
    assert result.matched is True
    assert result.match_stage == "normalized_key"
    assert result.confidence == 0.95
    assert result.target_id == "meta-llama/llama-3.2-3b-instruct"
    assert result.candidate_id == "meta-llama/llama-3.2-3b-instruct:free"


def test_stage2_human_display_names():
    # Human display name "DeepSeek R1" joining OpenRouter id
    target = {"name": "DeepSeek R1", "id": "deepseek-r1"}
    candidate = {"id": "deepseek/deepseek-r1", "source": "openrouter"}
    result = match_pair(target, candidate)
    assert result.matched is True
    assert result.match_stage == "normalized_key"
    assert result.confidence == 0.95

    # Human display name "Qwen 2.5 Coder 32B Instruct"
    target2 = {"name": "Qwen 2.5 Coder 32B Instruct", "id": "qwen-2.5-coder-32b"}
    candidate2 = {
        "id": "qwen/qwen-2.5-coder-32b-instruct",
        "source": "openrouter",
    }
    result2 = match_pair(target2, candidate2)
    assert result2.matched is True
    assert result2.match_stage == "normalized_key"
    assert result2.confidence == 0.95


def test_stage2_provider_prefix_join():
    target = {"id": "gemini:gemini-2.5-flash"}
    candidate = {"id": "google/gemini-2.5-flash", "source": "openrouter"}
    result = match_pair(target, candidate)
    assert result.matched is True
    assert result.match_stage == "normalized_key"
    assert result.confidence == 0.95


def test_stage3_guarded_fuzzy_match():
    # Compatible model where normalized strings have slight harmless variance
    target = {"id": "qwen/qwen-2.5-coder-32b-instruct"}
    candidate = {"id": "qwen/qwen-2.5-coder-32b", "source": "openrouter"}
    result = match_pair(target, candidate)
    assert result.matched is True
    assert result.match_stage in ("normalized_key", "guarded_fuzzy")
    assert result.confidence >= 0.80


# ============================================================================
# 4. Multi-Candidate Ranking & Filtering
# ============================================================================

def test_match_model_records_ranking():
    target = {"id": "meta-llama/llama-3.1-70b-instruct"}
    candidates = [
        # Colliding model (different params) - should be excluded
        {"id": "meta-llama/llama-3.1-8b-instruct", "source": "openrouter"},
        # Fuzzy match
        {"id": "meta-llama/llama-3.1-70b", "source": "source_b"},
        # Exact ID match
        {"id": "meta-llama/llama-3.1-70b-instruct", "source": "source_a"},
        # Normalized key match
        {"id": "openrouter:meta-llama/llama-3.1-70b-instruct", "source": "source_c"},
    ]

    results = match_model_records(target, candidates)
    # The 8b model MUST be excluded
    candidate_ids = [r.candidate_id for r in results]
    assert "meta-llama/llama-3.1-8b-instruct" not in candidate_ids
    assert len(results) >= 2

    # Verify descending confidence
    confidences = [r.confidence for r in results]
    assert confidences == sorted(confidences, reverse=True)
    # The exact match (confidence 1.0) must be first
    assert results[0].match_stage == "exact_id"
    assert results[0].confidence == 1.0


# ============================================================================
# 5. Fix Round 1 Regression Tests (Review Findings 1-4)
# ============================================================================

def test_empty_degenerate_inputs_rejected():
    """Finding 1: Empty and degenerate inputs must return matched=False."""
    res1 = match_pair({}, {})
    assert res1.matched is False
    assert res1.match_stage == "unmatched"
    assert res1.confidence == 0.0

    res2 = match_pair({"id": ""}, {"id": ""})
    assert res2.matched is False
    assert res2.match_stage == "unmatched"
    assert res2.confidence == 0.0

    res3 = match_pair({"id": "   "}, {"id": "   "})
    assert res3.matched is False
    assert res3.match_stage == "unmatched"
    assert res3.confidence == 0.0


def test_parse_llama_hyphen_param_version():
    """Finding 2: Hyphenated parameter count (3-8b) must not swallow params as decimal version."""
    ident = parse_model_id("llama-3-8b-instruct")
    assert ident.family == "llama"
    assert ident.version == "3"
    assert ident.params_b == 8.0

    # Must match "Llama 3 8B Instruct"
    target = {"name": "Llama 3 8B Instruct", "id": "llama-3-8b"}
    cand = {"id": "meta-llama/llama-3-8b-instruct", "source": "openrouter"}
    res = match_pair(target, cand)
    assert res.matched is True
    assert res.confidence >= 0.95


def test_parse_gemini_single_digit_version():
    """Finding 2 (cont): gemini-2-flash parses as version='2'."""
    ident = parse_model_id("gemini-2-flash")
    assert ident.family == "gemini"
    assert ident.version == "2"
    assert ident.size_tier == "flash"


def test_multi_size_family_parameterless_rejection():
    """Finding 3 & 4: Parameterless model vs sized model in multi-size family must reject."""
    ident_a = parse_model_id("qwen/qwen-2.5-coder")
    ident_b = parse_model_id("qwen/qwen-2.5-coder-32b")
    compat, reason = is_compatible_match(ident_a, ident_b)
    assert compat is False
    assert "parameter" in reason.lower()

    res = match_pair({"id": "qwen/qwen-2.5-coder"}, {"id": "qwen/qwen-2.5-coder-32b"})
    assert res.matched is False
    assert res.match_stage == "unmatched"
    assert "parameter" in res.rejection_reason.lower()

