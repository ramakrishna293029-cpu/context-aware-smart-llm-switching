"""Tests for LinUCB Dynamic Arms, PILOT Ridge Projection, Conversation Pinning, and Circuit Isolation.

Validates:
1. Free model $0.00 price preserves cost_factor = 1.0 (does not evaluate to 0.1).
2. Negative UCB scores do not suffer rank inversion when suitability increases.
3. "tier_1" substring does not match "tier_10".
4. save_state(":memory:") does not create directories or leak files.
5. Dynamic arm initialization on demand with bounded PILOT prior ([0.15, 0.50], lambda_prior=4.0).
6. Discounted LinUCB with prior regularization (gamma < 1.0).
7. Hot-swap arm epoch bumping routes only to active arm.
8. Sticky conversation pinning via conversation_id.
9. Provider circuit breaker :free isolation and Retry-After cooldown.
10. Semantic cache signature isolation on model swap.
"""

import math
from pathlib import Path
import time
import numpy as np
import pytest

from app.circuit import ProviderCircuit
from app.config import settings
from app.context import compute_tier_config_signature
from app.linucb import (
    LinUCBArm,
    LinUCBRouter,
    _compute_candidate_suitability,
    compute_pilot_prior,
    linucb_router,
)
from app.pipeline import (
    _completion_key,
    completion_cache_get,
    completion_cache_put,
    semantic_cache_search,
    clear_completion_cache,
)
from app.registry import ModelSpec
from app import tiers_store


@pytest.fixture(autouse=True)
def clean_cache_and_router():
    clear_completion_cache()
    yield
    clear_completion_cache()


def test_free_model_pricing_preserves_cost_factor_1_0():
    """Verify input_price_per_mtok == 0.0 results in cost_factor = 1.0, not evaluated as 0.1."""
    free_model = ModelSpec(
        model_id="openrouter:free-model",
        name="Free Model",
        provider="openrouter",
        endpoint_model="free/model:free",
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        input_price_per_mtok=0.0,
        output_price_per_mtok=0.0,
        expected_latency_ms=300.0,
        quality=0.8,
        reasoning=0.8,
        coding=0.8,
        context_window=32768,
        tier="tier_1",
    )
    paid_model = ModelSpec(
        model_id="openrouter:paid-model",
        name="Paid Model",
        provider="openrouter",
        endpoint_model="paid/model",
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.3,
        expected_latency_ms=300.0,
        quality=0.8,
        reasoning=0.8,
        coding=0.8,
        context_window=32768,
        tier="tier_1",
    )
    score_free = _compute_candidate_suitability(free_model, strategy="lowest_cost")
    score_paid = _compute_candidate_suitability(paid_model, strategy="lowest_cost")
    # For lowest_cost: cost_factor * 3.5 + q_factor * 0.5 + lat_factor * 1.0
    # For free_model: cost_factor = 1.0 / (1.0 + 0.0 * 3.0) = 1.0 -> 3.5 + 0.4 + 0.5 = 4.4
    # For paid_model: cost_factor = 1.0 / (1.0 + 0.1 * 3.0) = 1.0 / 1.3 = 0.76923
    assert score_free > score_paid
    # Specifically, free model cost component must be exactly 3.5 (from cost_factor=1.0)
    expected_free_score = 1.0 * 3.5 + 0.8 * 0.5 + 0.5 * 1.0
    assert abs(score_free - expected_free_score) < 1e-6


def test_negative_ucb_rank_monotonicity():
    """Verify negative UCB scores do not suffer rank inversion when suitability increases."""
    m_low = ModelSpec(
        model_id="m_low",
        name="Low Suitability Model",
        provider="groq",
        endpoint_model="m_low",
        api_key="key",
        base_url="https://api.groq.com",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.2,
        expected_latency_ms=300.0,
        quality=0.5,
        reasoning=0.5,
        coding=0.5,
        context_window=32768,
        tier="tier_1",
    )
    m_high = ModelSpec(
        model_id="m_high",
        name="High Suitability Model",
        provider="groq",
        endpoint_model="m_high",
        api_key="key",
        base_url="https://api.groq.com",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.2,
        expected_latency_ms=300.0,
        quality=0.95,
        reasoning=0.95,
        coding=0.95,
        context_window=32768,
        tier="tier_5",
    )

    router = LinUCBRouter(alpha=0.0)
    router.arms["m_low"] = LinUCBArm(model_id="m_low", d=16, alpha=0.0)
    router.arms["m_high"] = LinUCBArm(model_id="m_high", d=16, alpha=0.0)

    # Set negative expected rewards for both arms
    router.arms["m_low"].b = np.full(16, -1.0)
    router.arms["m_high"].b = np.full(16, -1.0)

    x_t = np.ones(16, dtype=np.float64) / 4.0  # unit norm

    decision = router.route(
        x_t,
        [m_low, m_high],
        strategy="balanced",
        task_type="reasoning",
        complexity="high",
    )
    # Higher suitability model m_high MUST be chosen over m_low
    assert decision.selected_model.model_id == "m_high"


def test_warm_start_defaults_tier_1_does_not_match_tier_10():
    """Verify 'tier_1' substring does not erroneously match 'tier_10' in warm_start_defaults."""
    router = LinUCBRouter()
    arm_t1 = router.get_or_create_arm("openrouter-tier_1")
    arm_t10 = router.get_or_create_arm("openrouter-tier_10")

    initial_t10_pulls = arm_t10.pull_count
    router.warm_start_defaults(force=True)

    # Tier 1 should have received pulls from canonical samples
    assert arm_t1.pull_count > 0
    # Tier 10 should NOT match tier_1 canonical sample rewards
    assert arm_t10.pull_count == initial_t10_pulls


def test_save_state_memory_isolation_no_file_leak(tmp_path):
    """Verify save_state(':memory:') cleanly skips filesystem writes and creates no files."""
    router = LinUCBRouter()
    memory_path = Path(":memory:")
    # Ensure :memory: does not exist before
    assert not memory_path.exists()

    router.save_state(":memory:")
    router.load_state(":memory:")

    # Ensure no literal file or directory named :memory: was created
    assert not memory_path.exists()
    assert not Path("./:memory:").exists()


def test_dynamic_arm_initialization_bounded_pilot_prior():
    """Verify on-demand dynamic arm creation sets PILOT prior in [0.15, 0.50] with lambda=4.0."""
    router = LinUCBRouter()
    m_dynamic = ModelSpec(
        model_id="openrouter:anthropic/claude-3.7-sonnet",
        name="Claude 3.7 Sonnet",
        provider="openrouter",
        endpoint_model="anthropic/claude-3.7-sonnet",
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        input_price_per_mtok=3.0,
        output_price_per_mtok=15.0,
        expected_latency_ms=900.0,
        quality=0.98,
        reasoning=0.97,
        coding=0.96,
        context_window=200000,
        tier="tier_7",
        capability_vector={
            "coding": 0.96,
            "deep_reasoning": 0.97,
            "math_logic": 0.94,
            "fast_routine": 0.40,
            "architecture_synthesis": 0.95,
            "long_context": 0.98,
            "agentic_tool_use": 0.92,
            "creative_writing": 0.90,
        },
    )

    prior = compute_pilot_prior(m_dynamic, d=16)
    norm = float(np.linalg.norm(prior))
    assert 0.15 <= norm <= 0.50 + 1e-6, f"Prior norm {norm} out of bounds [0.15, 0.50]"

    # Initialize arm dynamically
    arm = router.get_or_create_arm(m_dynamic.model_id, model=m_dynamic)
    assert arm.lambda_prior == 4.0
    # A should be lambda_prior * I_16
    np.testing.assert_allclose(arm.A, 4.0 * np.eye(16))
    # V should be inv(A) = 0.25 * I_16
    np.testing.assert_allclose(arm.V, 0.25 * np.eye(16))
    # Expected reward for a unit vector
    x_test = np.ones(16) / 4.0
    score = arm.get_score(x_test, alpha=1.0)
    # Expected uncertainty = alpha * sqrt(x^T V x) = 1.0 * sqrt(0.25) = 0.50
    assert abs(score.uncertainty - 0.50) < 1e-5


def test_dlinucb_gamma_discounted_prior_regularization():
    """Verify regularized dLinUCB update with gamma < 1.0 decays towards prior."""
    prior = np.ones(16) / 4.0 * 0.3  # norm = 0.3
    arm = LinUCBArm(
        model_id="test_arm",
        d=16,
        alpha=1.0,
        lambda_prior=4.0,
        theta_prior=prior,
        gamma=0.90,
    )
    x_t = np.zeros(16)
    x_t[0] = 1.0  # unit vector along dim 0
    reward = 1.0

    arm.update(x_t, reward)
    # Check that A and b decayed before adding rank-1 update
    # A was 4.0 * I. After gamma=0.90: 0.90 * 4.0 * I + 0.10 * 4.0 * I + outer(x, x) = 4.0 * I + outer(x, x)
    assert arm.A[0, 0] == 5.0  # 4.0 + 1.0
    assert arm.A[1, 1] == 4.0  # 4.0
    # b was 4.0 * prior. After decay: 0.9 * 4.0 * prior + 0.1 * 4.0 * prior + reward * x = 4.0 * prior + x
    expected_b = 4.0 * prior + x_t
    np.testing.assert_allclose(arm.b, expected_b, atol=1e-6)


def test_hot_swap_arm_epoch_bumping_routes_active_arm():
    """Verify when arm_epoch is bumped on a tier, previous arm is archived and only active epoch routes."""
    router = LinUCBRouter()
    m_v1 = ModelSpec(
        model_id="tier_1_model",
        name="Tier 1 V1",
        provider="groq",
        endpoint_model="model_v1",
        api_key="key",
        base_url="https://api.groq.com",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.2,
        expected_latency_ms=200.0,
        quality=0.7,
        reasoning=0.7,
        coding=0.7,
        context_window=32768,
        tier="tier_1",
        arm_epoch=1,
    )
    arm_v1 = router.get_or_create_arm(m_v1.model_id, model=m_v1, arm_epoch=1)
    arm_v1.pull_count = 50
    arm_v1.total_reward = 45.0

    # Swapped model at epoch 2
    m_v2 = ModelSpec(
        model_id="tier_1_model",
        name="Tier 1 V2",
        provider="groq",
        endpoint_model="model_v2",
        api_key="key",
        base_url="https://api.groq.com",
        input_price_per_mtok=0.1,
        output_price_per_mtok=0.2,
        expected_latency_ms=200.0,
        quality=0.85,
        reasoning=0.85,
        coding=0.85,
        context_window=32768,
        tier="tier_1",
        arm_epoch=2,
    )

    x_t = np.ones(16) / 4.0
    decision = router.route(x_t, [m_v2])

    active_arm = router.arms["tier_1_model"]
    assert active_arm.arm_epoch == 2
    assert active_arm.pull_count == 0  # fresh active arm
    assert active_arm.lambda_prior == 4.0  # PILOT prior initialized
    assert getattr(arm_v1, "archived", False) is True


def test_conversation_pinning_sticky_multi_turn():
    """Verify conversation_id persists sticky tier/model assignment across turns."""
    conv_id = "test-session-pin-999"

    # Set initial pin
    pin = tiers_store.get_or_set_conversation_pin(
        conversation_id=conv_id,
        tier_id="tier_3",
        model_key="gemini:gemini-3.6-flash",
        arm_epoch=1,
    )
    assert pin is not None
    assert pin["tier_id"] == "tier_3"

    # Retrieve pin
    retrieved = tiers_store.get_or_set_conversation_pin(conversation_id=conv_id)
    assert retrieved is not None
    assert retrieved["tier_id"] == "tier_3"
    assert retrieved["model_key"] == "gemini:gemini-3.6-flash"


def test_circuit_breaker_free_isolation_and_retry_after():
    """Verify :free model 429 does not trip paid models and Retry-After sets cooldown."""
    circuit = ProviderCircuit(fail_threshold=2, cooldown_s=30.0)

    free_model = ModelSpec(
        model_id="openrouter:free-model",
        name="Free Model",
        provider="openrouter",
        endpoint_model="google/gemma-2-9b-it:free",
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        input_price_per_mtok=0.0,
        output_price_per_mtok=0.0,
        expected_latency_ms=300.0,
        quality=0.8,
        reasoning=0.8,
        coding=0.8,
        context_window=32768,
        tier="tier_1",
    )
    paid_model = ModelSpec(
        model_id="openrouter:paid-model",
        name="Paid Model",
        provider="openrouter",
        endpoint_model="anthropic/claude-3.5-sonnet",
        api_key="key",
        base_url="https://openrouter.ai/api/v1",
        input_price_per_mtok=3.0,
        output_price_per_mtok=15.0,
        expected_latency_ms=900.0,
        quality=0.95,
        reasoning=0.95,
        coding=0.95,
        context_window=200000,
        tier="tier_6",
    )

    # Free model encounters 429 with Retry-After: 60s
    circuit.failure(free_model, status_code=429, cooldown_s=60.0)

    # Free model should now be blocked
    assert circuit.allow(free_model) is False
    # Paid model on openrouter MUST still be allowed! (:free isolation)
    assert circuit.allow(paid_model) is True

    # Account-level auth failure (401) on openrouter
    circuit.failure(paid_model, status_code=401)
    # Both paid and free models on openrouter should now be blocked
    assert circuit.allow(paid_model) is False
    assert circuit.allow(free_model) is False


def test_semantic_cache_signature_isolation_on_model_swap():
    """Verify tier model swap invalidates semantic cache hits via config signature hashing."""
    m1 = ModelSpec(
        model_id="gemini-tier_1",
        name="T1",
        provider="gemini",
        endpoint_model="gemini-3.5-flash-lite",
        api_key="k",
        base_url="url",
        input_price_per_mtok=0.075,
        output_price_per_mtok=0.3,
        expected_latency_ms=250.0,
        quality=0.82,
        reasoning=0.8,
        coding=0.8,
        context_window=100000,
        tier="tier_1",
        arm_epoch=1,
    )
    sig_epoch_1 = compute_tier_config_signature([m1])

    vec = np.ones(16) / 4.0
    payload = {
        "text": "cached response from model v1",
        "strategy": "balanced",
        "vector": vec.tolist(),
        "config_signature": sig_epoch_1,
    }
    key_epoch_1 = _completion_key("test query", [], "balanced", "gemini-tier_1", sig_epoch_1)
    completion_cache_put(key_epoch_1, payload)

    # Cache hit under epoch 1 signature
    hit = semantic_cache_search(vec, strategy="balanced", config_signature=sig_epoch_1)
    assert hit is not None
    assert hit["text"] == "cached response from model v1"

    # Model swapped to epoch 2
    m1_swapped = ModelSpec(
        model_id="gemini-tier_1",
        name="T1 Swapped",
        provider="gemini",
        endpoint_model="gemini-3.6-flash-lite",
        api_key="k",
        base_url="url",
        input_price_per_mtok=0.075,
        output_price_per_mtok=0.3,
        expected_latency_ms=250.0,
        quality=0.85,
        reasoning=0.85,
        coding=0.85,
        context_window=100000,
        tier="tier_1",
        arm_epoch=2,
    )
    sig_epoch_2 = compute_tier_config_signature([m1_swapped])
    assert sig_epoch_1 != sig_epoch_2

    # Under epoch 2 signature, searching for the same query MUST return None (no stale cache)
    hit_swapped = semantic_cache_search(vec, strategy="balanced", config_signature=sig_epoch_2)
    assert hit_swapped is None
