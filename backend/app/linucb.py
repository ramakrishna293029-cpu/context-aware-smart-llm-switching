"""Disjoint LinUCB Contextual Bandit Router for LLM Switching.

Implements ridge regression with Sherman-Morrison rank-1 online inverse covariance
updates, upper confidence bound (UCB) action selection, and thread-safe persistence.
"""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .config import settings
from .registry import ModelSpec

# Default 6 core architecture model tiers managed by LinUCB
CORE_TIERS: Tuple[str, ...] = (
    "gemini-tier_1",
    "groq-tier_2",
    "gemini-tier_3",
    "groq-tier_4",
    "groq-tier_5",
    "gemini-tier_6",
)

# Maximum safe absolute magnitude for reward feedback
MAX_REWARD_MAGNITUDE: float = 1e6


@dataclass
class BanditScore:
    """Exploration and exploitation evaluation metrics for a single model arm."""
    model_id: str
    ucb_score: float
    expected_reward: float
    uncertainty: float
    pull_count: int


@dataclass
class BanditDecision:
    """Action selection output from the LinUCB contextual bandit."""
    selected_model: ModelSpec
    fallback_chain: List[ModelSpec]
    scores: Dict[str, BanditScore]
    x_t: np.ndarray


class LinUCBArm:
    """Disjoint LinUCB Arm maintaining ridge regression parameters for a single LLM tier.

    Parameters:
        model_id: Identifier string of the model/tier.
        d: Context feature dimensionality (default: 16).
        alpha: Exploration parameter (default: 1.0, must be non-negative).
        lambda_prior: Prior regularizer weight (default: 1.0, 4.0 for dynamic arms).
        theta_prior: Optional prior mean vector in R^d.
        gamma: Discounting forgetting factor (default: 1.0).
        arm_epoch: Version epoch for tier model assignment (default: 1).
        archived: Whether this arm has been retired due to model swap.

    Attributes:
        A: (d, d) Covariance matrix initialized to lambda_prior * I_d (float64).
        b: (d,) Bias / response vector initialized to lambda_prior * theta_prior (float64).
        V: (d, d) Inverse covariance matrix initialized to (1 / lambda_prior) * I_d (float64).
        pull_count: Total number of updates received.
        total_reward: Cumulative scalar reward received.
    """

    def __init__(
        self,
        model_id: str,
        d: int = 16,
        alpha: float = 1.0,
        lambda_prior: float = 1.0,
        theta_prior: Optional[np.ndarray] = None,
        gamma: float = 1.0,
        arm_epoch: int = 1,
        archived: bool = False,
    ) -> None:
        self.model_id: str = str(model_id)
        self.d: int = int(d)
        effective_alpha = float(alpha)
        if effective_alpha < 0.0:
            raise ValueError(
                f"Exploration parameter alpha must be non-negative, got {effective_alpha}"
            )
        self.alpha: float = effective_alpha
        self.lambda_prior: float = float(lambda_prior)
        self.arm_epoch: int = int(arm_epoch)
        self.archived: bool = bool(archived)
        self.gamma: float = float(gamma)

        if theta_prior is not None:
            self.theta_prior: Optional[np.ndarray] = np.asarray(
                theta_prior, dtype=np.float64
            ).reshape(-1).copy()
            if self.theta_prior.shape[0] != self.d:
                raise ValueError(
                    f"theta_prior dimension mismatch: expected {self.d}, got {self.theta_prior.shape[0]}"
                )
        else:
            self.theta_prior = None

        # Prior-informed ridge initialization: A = lambda_prior * I_d
        self.A: np.ndarray = self.lambda_prior * np.eye(self.d, dtype=np.float64)
        if self.theta_prior is not None:
            self.b: np.ndarray = self.lambda_prior * self.theta_prior.copy()
        else:
            self.b: np.ndarray = np.zeros(self.d, dtype=np.float64)

        if self.lambda_prior > 0.0:
            self.V: np.ndarray = (1.0 / self.lambda_prior) * np.eye(self.d, dtype=np.float64)
        else:
            self.V: np.ndarray = np.eye(self.d, dtype=np.float64)

        self.pull_count: int = 0
        self.total_reward: float = 0.0
        self._lock: threading.Lock = threading.Lock()

    def get_score(
        self, x_t: np.ndarray, alpha: Optional[float] = None
    ) -> BanditScore:
        """Atomically computes and returns a BanditScore under arm lock.

        Formula:
            theta_hat = V @ b
            expected_reward = theta_hat @ x_t
            uncertainty = effective_alpha * sqrt(max(0.0, x_t @ V @ x_t))
            ucb_score = expected_reward + uncertainty

        Returns:
            BanditScore with atomic pull_count and metrics snapshot.
        """
        x_vec = np.asarray(x_t, dtype=np.float64).reshape(-1)
        if x_vec.shape[0] != self.d:
            raise ValueError(
                f"Feature vector dimension mismatch: expected {self.d}, got {x_vec.shape[0]}"
            )
        if not np.all(np.isfinite(x_vec)):
            raise ValueError("Feature vector x_t contains non-finite values (NaN or Inf).")

        effective_alpha = self.alpha if alpha is None else float(alpha)
        if effective_alpha < 0.0:
            raise ValueError(
                f"Exploration parameter alpha must be non-negative, got {effective_alpha}"
            )

        with self._lock:
            # theta_hat = V @ b
            theta_hat = self.V @ self.b
            expected_reward = float(np.dot(theta_hat, x_vec))

            # uncertainty = effective_alpha * sqrt(max(0.0, x_t @ V @ x_t))
            quad_form = float(np.dot(x_vec, self.V @ x_vec))
            uncertainty = float(effective_alpha * math.sqrt(max(0.0, quad_form)))
            ucb_score = expected_reward + uncertainty

            return BanditScore(
                model_id=self.model_id,
                ucb_score=ucb_score,
                expected_reward=expected_reward,
                uncertainty=uncertainty,
                pull_count=self.pull_count,
            )

    def compute_ucb(
        self, x_t: np.ndarray, alpha: Optional[float] = None
    ) -> Tuple[float, float, float]:
        """Computes Upper Confidence Bound score for context vector x_t.

        Returns:
            (ucb_score, expected_reward, uncertainty)
        """
        score = self.get_score(x_t, alpha=alpha)
        return (score.ucb_score, score.expected_reward, score.uncertainty)

    def update(self, x_t: np.ndarray, reward: float, gamma: Optional[float] = None) -> None:
        """Online rank-1 Sherman-Morrison update of parameters given context and reward.

        Formula:
            When forgetting factor gamma < 1.0 is active:
                A <- gamma * A + (1 - gamma) * lambda_prior * I_d
                b <- gamma * b + (1 - gamma) * lambda_prior * theta_prior
                V <- inv(A)
            Then rank-1 update:
                b <- b + reward * x_t
                A <- A + outer(x_t, x_t)
                denom = 1.0 + x_t @ V @ x_t
                V <- V - (V @ outer(x_t, x_t) @ V) / denom
                Re-conditions V = inv(A) every 500 pulls.
        """
        x_vec = np.asarray(x_t, dtype=np.float64).reshape(-1)
        if x_vec.shape[0] != self.d:
            raise ValueError(
                f"Feature vector dimension mismatch: expected {self.d}, got {x_vec.shape[0]}"
            )
        if not np.all(np.isfinite(x_vec)):
            raise ValueError("Feature vector x_t contains non-finite values (NaN or Inf).")

        r = float(reward)
        if math.isnan(r) or math.isinf(r):
            raise ValueError(f"Invalid reward value (NaN or Inf): {reward}")
        if abs(r) > MAX_REWARD_MAGNITUDE:
            raise ValueError(
                f"Reward magnitude exceeds numerical stability threshold (abs(r) <= {MAX_REWARD_MAGNITUDE}): {reward}"
            )

        eff_gamma = self.gamma if gamma is None else float(gamma)

        with self._lock:
            # Regularized dLinUCB decay when forgetting factor gamma < 1.0
            if eff_gamma < 1.0:
                self.A = eff_gamma * self.A + (1.0 - eff_gamma) * self.lambda_prior * np.eye(self.d, dtype=np.float64)
                if self.theta_prior is not None:
                    self.b = eff_gamma * self.b + (1.0 - eff_gamma) * self.lambda_prior * self.theta_prior
                else:
                    self.b = eff_gamma * self.b
                self.V = np.linalg.inv(self.A)
                self.V = 0.5 * (self.V + self.V.T)
                self.A = 0.5 * (self.A + self.A.T)

            # Update bias vector: b <- b + reward * x_t
            self.b += r * x_vec

            # Update covariance matrix: A <- A + outer(x_t, x_t)
            self.A += np.outer(x_vec, x_vec)

            # Sherman-Morrison rank-1 update:
            # V_{t+1} = V_t - (V_t @ outer(x, x) @ V_t) / (1.0 + x^T @ V_t @ x)
            denom = 1.0 + float(np.dot(x_vec, self.V @ x_vec))
            if denom <= 0.0 or math.isnan(denom) or math.isinf(denom):
                self.V = np.linalg.inv(self.A)
            else:
                vx = self.V @ x_vec
                self.V -= np.outer(vx, vx) / denom

            # Enforce exact numerical symmetry
            self.V = 0.5 * (self.V + self.V.T)
            self.A = 0.5 * (self.A + self.A.T)

            self.pull_count += 1
            self.total_reward += r

            # Re-condition every 500 pulls to prevent floating-point drift
            if self.pull_count % 500 == 0:
                self.V = np.linalg.inv(self.A)
                self.V = 0.5 * (self.V + self.V.T)


def _compute_candidate_suitability(
    model: ModelSpec,
    strategy: Optional[str] = None,
    task_type: Optional[str] = None,
    complexity: Optional[str] = None,
    estimated_input_tokens: int = 0,
) -> float:
    """Computes a deterministic context and strategy suitability score.

    Ensures domain-specialized routing according to the 6-tier architecture:
      - Low-complexity / Fastpass: Tier 1 (Gemini Flash-Lite) & Tier 2 (Groq 20B)
      - Medium Balanced: Tier 3 (Gemini 3.6 Flash)
      - Coding Specialist: Tier 4 (Groq Qwen3.8 27B)
      - Advanced Reasoning / Math: Tier 5 (Groq GPT-OSS 120B)
      - High Complexity / Frontier Synthesis: Tier 6 (Gemini 3.8 Flash)
    """
    strat = (strategy or "balanced").lower().strip()
    t_type = (task_type or "general").lower().strip()
    comp = (complexity or "medium").lower().strip()

    tier_label = (getattr(model, "tier", "") or "").lower().strip()
    mid = (getattr(model, "model_id", "") or "").lower().strip()
    m_name = (getattr(model, "endpoint_model", "") or "").lower().strip()

    price = getattr(model, "input_price_per_mtok", None)
    if price is None:
        price = 0.1
    cost_factor = 1.0 / (1.0 + price * 3.0)
    lat = getattr(model, "expected_latency_ms", 300.0) or 300.0
    lat_factor = 1.0 / (1.0 + lat / 300.0)
    q_factor = getattr(model, "quality", 0.8) or 0.8
    c_factor = getattr(model, "coding", 0.8) or 0.8
    r_factor = getattr(model, "reasoning", 0.8) or 0.8
    safe_ctx = getattr(model, "benchmark_safe_context_window", getattr(model, "context_window", 128000)) or 128000

    # Specific operational strategy overrides
    if strat == "lowest_cost":
        return cost_factor * 3.5 + q_factor * 0.5 + lat_factor * 1.0
    if strat == "fastest":
        return lat_factor * 3.5 + cost_factor * 1.0 + q_factor * 0.5
    if strat == "highest_quality":
        return q_factor * 3.0 + r_factor * 2.0 + c_factor * 1.0

    # Base suitability
    score = q_factor * 1.5 + cost_factor * 1.2 + lat_factor * 0.8

    # Long-context input boost for proven high-retention windows when payload > 8K tokens
    if estimated_input_tokens > 8000:
        if safe_ctx >= 200000:
            score += 2.8
        elif safe_ctx <= 32768:
            score -= 2.5

    # 1. Low complexity / Routine / Fastpass / Simple Factual / Routine Summary
    if comp == "low" or t_type in ("greeting", "fastpass", "summarization", "routine"):
        if tier_label in ("tier_1", "tier_2") or "tier_1" in mid or "tier_2" in mid:
            score += 3.5
        elif tier_label == "tier_3" or "tier_3" in mid:
            score -= 2.0
        elif tier_label in ("tier_5", "tier_6") or "tier_5" in mid or "tier_6" in mid:
            score -= 3.5

    # 2. Coding Specialist (Tier 4)
    elif t_type in ("coding", "debugging") or "coder" in m_name:
        if tier_label == "tier_4" or "tier_4" in mid or "qwen" in m_name:
            score += 4.0
        elif tier_label == "tier_6" or "tier_6" in mid:
            score += 0.5
        else:
            score -= 1.0

    # 3. Advanced Reasoning & Mathematics (Tier 5)
    elif t_type in ("reasoning", "math", "mathematics"):
        if tier_label == "tier_5" or "tier_5" in mid or "120b" in m_name:
            score += 4.0
        elif tier_label == "tier_6" or "tier_6" in mid:
            score += 1.0
        else:
            score -= 1.0

    # 4. Architecture / Frontier Multi-Domain Synthesis (Tier 6)
    elif t_type in ("architecture", "frontier", "synthesis") or comp == "high":
        if tier_label == "tier_6" or "tier_6" in mid:
            score += 4.5
        elif tier_label == "tier_5" or "tier_5" in mid:
            score += 1.0
        else:
            score -= 0.5

    # 5. Medium Complexity Balanced Workhorse (Tier 3)
    else:
        if tier_label == "tier_3" or "tier_3" in mid:
            score += 2.5
        elif tier_label in ("tier_1", "tier_2") or "tier_1" in mid or "tier_2" in mid:
            score += 1.0

    return max(0.1, score)


_PROTOTYPES_LOCK = threading.Lock()
_PROTOTYPE_CACHE: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None


def _get_prototype_vectors() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Retrieves unit-normalized domain prototype feature vectors from frozen SEED_CORPUS."""
    global _PROTOTYPE_CACHE
    if _PROTOTYPE_CACHE is not None:
        return _PROTOTYPE_CACHE

    with _PROTOTYPES_LOCK:
        if _PROTOTYPE_CACHE is not None:
            return _PROTOTYPE_CACHE
        from .features import feature_extractor, SEED_CORPUS

        # Domain slices: Code (0..16), Math/Logic (16..28), Conversational (28..40), Architecture (40..50)
        v_code = np.mean([feature_extractor.extract(s) for s in SEED_CORPUS[0:16]], axis=0)
        v_math = np.mean([feature_extractor.extract(s) for s in SEED_CORPUS[16:28]], axis=0)
        v_conv = np.mean([feature_extractor.extract(s) for s in SEED_CORPUS[28:40]], axis=0)
        v_arch = np.mean([feature_extractor.extract(s) for s in SEED_CORPUS[40:50]], axis=0)

        def _unit(v: np.ndarray) -> np.ndarray:
            norm = float(np.linalg.norm(v))
            return v / norm if norm > 1e-9 else np.ones(16) / 4.0

        _PROTOTYPE_CACHE = (_unit(v_code), _unit(v_math), _unit(v_conv), _unit(v_arch))
        return _PROTOTYPE_CACHE


def compute_pilot_prior(
    model: Union[ModelSpec, Dict[str, Any], str],
    d: int = 16,
) -> np.ndarray:
    """Computes a PILOT regularized ridge projection prior mean vector theta_prior.

    Parameters:
        model: ModelSpec, dictionary of model metadata, or model_id string.
        d: Context feature dimensionality (default 16).

    Returns:
        theta_prior: (d,) float64 ndarray with L2 norm bounded strictly in [0.15, 0.50].
    """
    caps: Dict[str, float] = {}

    if isinstance(model, ModelSpec):
        if model.capability_vector:
            caps = dict(model.capability_vector)
        else:
            try:
                from . import capability_profiler
                prof = capability_profiler.get_capability_profile(model.model_id) or capability_profiler.get_capability_profile(f"{model.provider}:{model.endpoint_model}")
                if prof and "capabilities" in prof:
                    caps = dict(prof["capabilities"])
            except Exception:
                pass
        if not caps:
            caps = {
                "coding": getattr(model, "coding", 0.8) or 0.8,
                "deep_reasoning": getattr(model, "reasoning", 0.8) or 0.8,
                "math_logic": getattr(model, "reasoning", 0.8) or 0.8,
                "fast_routine": 0.9 if (getattr(model, "expected_latency_ms", 300) or 300) < 300 else 0.6,
                "architecture_synthesis": getattr(model, "quality", 0.8) or 0.8,
                "long_context": 0.8,
            }
    elif isinstance(model, dict):
        if "capability_vector" in model and isinstance(model["capability_vector"], dict):
            caps = dict(model["capability_vector"])
        elif "capabilities" in model and isinstance(model["capabilities"], dict):
            caps = dict(model["capabilities"])
        else:
            mid = model.get("model_id") or model.get("endpoint_model") or ""
            try:
                from . import capability_profiler
                prof = capability_profiler.get_capability_profile(mid)
                if prof and "capabilities" in prof:
                    caps = dict(prof["capabilities"])
            except Exception:
                pass
        if not caps:
            caps = {
                "coding": model.get("coding", 0.8) or 0.8,
                "deep_reasoning": model.get("reasoning", 0.8) or 0.8,
                "math_logic": model.get("reasoning", 0.8) or 0.8,
                "fast_routine": 0.7,
                "architecture_synthesis": model.get("quality", 0.8) or 0.8,
                "long_context": 0.8,
            }
    elif isinstance(model, str):
        try:
            from . import capability_profiler
            prof = capability_profiler.get_capability_profile(model)
            if prof and "capabilities" in prof:
                caps = dict(prof["capabilities"])
        except Exception:
            pass
        if not caps:
            caps = {
                "coding": 0.7,
                "deep_reasoning": 0.7,
                "math_logic": 0.7,
                "fast_routine": 0.7,
                "architecture_synthesis": 0.7,
                "long_context": 0.7,
            }

    v_code, v_math, v_conv, v_arch = _get_prototype_vectors()

    y_code = float(caps.get("coding", 0.5))
    y_math = float(0.5 * caps.get("deep_reasoning", 0.5) + 0.5 * caps.get("math_logic", 0.5))
    y_conv = float(caps.get("fast_routine", 0.5))
    y_arch = float(0.5 * caps.get("architecture_synthesis", 0.5) + 0.5 * caps.get("long_context", 0.5))

    X = np.stack([v_code, v_math, v_conv, v_arch])  # (4, 16)
    y = np.array([y_code, y_math, y_conv, y_arch], dtype=np.float64)

    lambda_reg = 0.50
    gram = X @ X.T + lambda_reg * np.eye(4, dtype=np.float64)
    theta = X.T @ np.linalg.solve(gram, y)

    norm = float(np.linalg.norm(theta))
    if norm < 0.15:
        if norm < 1e-9:
            theta = np.ones(d, dtype=np.float64) / math.sqrt(d) * 0.15
        else:
            theta = theta * (0.15 / norm)
    elif norm > 0.50:
        theta = theta * (0.50 / norm)

    return theta.astype(np.float64)


class LinUCBRouter:
    """Disjoint LinUCB contextual bandit router for model tier action selection."""

    def __init__(self, d: int = 16, alpha: float = 1.0) -> None:
        self.d: int = int(d)
        init_alpha = float(alpha)
        if init_alpha < 0.0:
            raise ValueError(
                f"Exploration parameter alpha must be non-negative, got {init_alpha}"
            )
        self.alpha: float = init_alpha
        self._lock: threading.RLock = threading.RLock()
        self.arms: Dict[str, LinUCBArm] = {
            tier: LinUCBArm(model_id=tier, d=self.d, alpha=self.alpha)
            for tier in CORE_TIERS
        }
        self._archived_arms: Dict[str, LinUCBArm] = {}

    def reset(self) -> None:
        """Resets all arms and clears any dynamically added arms."""
        with self._lock:
            self.arms = {
                tier: LinUCBArm(model_id=tier, d=self.d, alpha=self.alpha)
                for tier in CORE_TIERS
            }
            self._archived_arms.clear()

    def get_or_create_arm(
        self,
        model_id: str,
        d: Optional[int] = None,
        alpha: Optional[float] = None,
        model: Optional[ModelSpec] = None,
        arm_epoch: Optional[int] = None,
    ) -> LinUCBArm:
        """Retrieves an existing arm for model_id or creates one dynamically with PILOT prior."""
        with self._lock:
            target_epoch = arm_epoch if arm_epoch is not None else (getattr(model, "arm_epoch", 1) or 1)
            arm_d = self.d if d is None else int(d)
            arm_alpha = self.alpha if alpha is None else float(alpha)

            if model_id in self.arms:
                existing = self.arms[model_id]
                # If tier model assignment changed (epoch bumped), archive old arm
                if existing.arm_epoch != target_epoch:
                    existing.archived = True
                    self._archived_arms[f"{model_id}:epoch_{existing.arm_epoch}"] = existing
                    prior = compute_pilot_prior(model or model_id, d=arm_d)
                    new_arm = LinUCBArm(
                        model_id=model_id,
                        d=arm_d,
                        alpha=arm_alpha,
                        lambda_prior=4.0,
                        theta_prior=prior,
                        arm_epoch=target_epoch,
                    )
                    self.arms[model_id] = new_arm
                    return new_arm
                return existing

            # Dynamic arm creation
            is_starter = (model_id in CORE_TIERS or model_id == "gemini-analyzer" or getattr(model, "tier", None) == "analyzer")
            if is_starter and target_epoch == 1:
                # Canonical starter tier initialization preserving exact golden baseline
                self.arms[model_id] = LinUCBArm(
                    model_id=model_id,
                    d=arm_d,
                    alpha=arm_alpha,
                    lambda_prior=1.0,
                    theta_prior=None,
                    arm_epoch=target_epoch,
                )
            else:
                # Dynamic model or swapped tier: initialize with bounded PILOT regularized prior
                prior = compute_pilot_prior(model or model_id, d=arm_d)
                self.arms[model_id] = LinUCBArm(
                    model_id=model_id,
                    d=arm_d,
                    alpha=arm_alpha,
                    lambda_prior=4.0,
                    theta_prior=prior,
                    arm_epoch=target_epoch,
                )
            return self.arms[model_id]

    def route(
        self,
        x_t: np.ndarray,
        eligible_models: List[ModelSpec],
        alpha: Optional[float] = None,
        strategy: Optional[str] = None,
        task_type: Optional[str] = None,
        complexity: Optional[str] = None,
        estimated_input_tokens: int = 0,
    ) -> BanditDecision:
        """Routes prompt context across eligible models using Disjoint LinUCB.

        Args:
            x_t: 16-dimensional context feature vector.
            eligible_models: Filtered list of models satisfying hard constraints.
            alpha: Optional exploration multiplier override (must be non-negative).
            strategy: Optional routing strategy ('balanced', 'lowest_cost', 'fastest', 'highest_quality').
            task_type: Optional query task category ('coding', 'reasoning', 'math', 'factual', 'general').
            complexity: Optional query complexity assessment ('low', 'medium', 'high').

        Returns:
            BanditDecision with selected model, ranked fallback chain, and scores.

        Raises:
            ValueError: If eligible_models is empty, x_t is non-finite, or alpha < 0.
        """
        if not eligible_models:
            raise ValueError("No eligible models provided for routing.")

        # Defensive copy to prevent retroactive mutation by external caller
        x_vec = np.array(x_t, dtype=np.float64, copy=True).reshape(-1)
        if x_vec.shape[0] != self.d:
            raise ValueError(
                f"Feature vector dimension mismatch: expected {self.d}, got {x_vec.shape[0]}"
            )
        if not np.all(np.isfinite(x_vec)):
            raise ValueError("Feature vector x_t contains non-finite values (NaN or Inf).")

        effective_alpha = self.alpha if alpha is None else float(alpha)
        if effective_alpha < 0.0:
            raise ValueError(
                f"Exploration parameter alpha must be non-negative, got {effective_alpha}"
            )

        scores: Dict[str, BanditScore] = {}
        scored_pairs: List[Tuple[ModelSpec, float]] = []

        # Vectorized evaluation across all candidate arms in a single batched pass
        arms_list = [
            self.get_or_create_arm(
                model.model_id,
                model=model,
                arm_epoch=getattr(model, "arm_epoch", 1) or 1,
            )
            for model in eligible_models
        ]
        pull_counts = [arm.pull_count for arm in arms_list]

        # Stack V and b for batch matrix multiplication
        V_stack = np.stack([arm.V for arm in arms_list])  # (K, d, d)
        b_stack = np.stack([arm.b for arm in arms_list])  # (K, d)

        # Batch compute theta_hat = V @ b: (K, d)
        theta_stack = np.einsum('kij,kj->ki', V_stack, b_stack)
        expected_rewards = np.dot(theta_stack, x_vec)  # (K,)

        # Batch compute quadratic form x^T @ V @ x: (K,)
        Vx = np.einsum('kij,j->ki', V_stack, x_vec)
        quad_forms = np.einsum('ki,i->k', Vx, x_vec)
        uncertainties = effective_alpha * np.sqrt(np.maximum(0.0, quad_forms))
        ucb_scores = expected_rewards + uncertainties

        for idx, model in enumerate(eligible_models):
            u_score = float(ucb_scores[idx])
            e_reward = float(expected_rewards[idx])
            unc = float(uncertainties[idx])
            p_count = pull_counts[idx]

            score_obj = BanditScore(
                model_id=model.model_id,
                ucb_score=u_score,
                expected_reward=e_reward,
                uncertainty=unc,
                pull_count=p_count,
            )
            scores[model.model_id] = score_obj
            scored_pairs.append((model, u_score))

        # Sort descending by selection score
        # When task context (task_type / complexity) or an operational strategy is present,
        # blend the LinUCB score with candidate suitability to ensure domain-specialized routing
        # (coding -> Tier 4, reasoning/math -> Tier 5, routine -> Tier 1/2, balanced general -> Tier 3, frontier -> Tier 6).
        # Monotonic suitability bonus prevents negative-score rank inversion.
        # When neither is provided (pure regression test mode), preserve strict descending UCB ordering.
        if (task_type is not None or complexity is not None or estimated_input_tokens > 8000) or (strategy and strategy in ("lowest_cost", "fastest", "highest_quality")):
            scored_pairs.sort(
                key=lambda pair: (
                    pair[1] + 0.50 * (_compute_candidate_suitability(pair[0], strategy, task_type, complexity, estimated_input_tokens) / 5.0),
                    round(pair[1], 5),
                    _compute_candidate_suitability(pair[0], strategy, task_type, complexity, estimated_input_tokens),
                ),
                reverse=True,
            )
        else:
            scored_pairs.sort(
                key=lambda pair: (
                    round(pair[1], 5),
                    _compute_candidate_suitability(pair[0], strategy, task_type, complexity, estimated_input_tokens),
                ),
                reverse=True,
            )

        selected_model = scored_pairs[0][0]
        remaining = [model for model, _ in scored_pairs[1:]]

        is_heavy_reasoning = (task_type in ("reasoning", "math", "architecture")) or (complexity == "high")
        is_coding = (task_type == "coding")

        if task_type is None and strategy is None:
            # Pure bandit routing without task/strategy override preserves strict UCB descending order
            fallback_chain = remaining
        elif is_heavy_reasoning:
            # For heavy reasoning, prioritize high capability / reasoning tiers
            def heavy_fallback_rank(m: ModelSpec) -> int:
                t = (m.tier or "").lower()
                if "tier_5" in t or "tier_10" in t:
                    return 0
                if "tier_6" in t or "tier_9" in t:
                    return 1
                if "tier_4" in t or "tier_8" in t:
                    return 2
                return 3
            remaining.sort(key=heavy_fallback_rank)
            fallback_chain = remaining
        elif is_coding:
            # For coding, prioritize coding specialist tiers (T4, T7, T8) then high capability
            def coding_fallback_rank(m: ModelSpec) -> int:
                t = (m.tier or "").lower()
                if "tier_4" in t or "tier_7" in t or "tier_8" in t:
                    return 0
                if "tier_5" in t or "tier_6" in t:
                    return 1
                if "tier_2" in t:
                    return 2
                return 3
            remaining.sort(key=coding_fallback_rank)
            fallback_chain = remaining
        else:
            # Routine, general, qa, conversation: fallback to fast, reliable tiers first (T2, T1, T3)
            def general_fallback_rank(m: ModelSpec) -> int:
                t = (m.tier or "").lower()
                if "tier_2" in t:
                    return 0
                if "tier_1" in t:
                    return 1
                if "tier_3" in t:
                    return 2
                if "tier_4" in t:
                    return 3
                return 4
            remaining.sort(key=general_fallback_rank)
            fallback_chain = remaining

        return BanditDecision(
            selected_model=selected_model,
            fallback_chain=fallback_chain,
            scores=scores,
            x_t=x_vec,
        )

    def warm_start_defaults(
        self,
        active_models: Optional[List[ModelSpec]] = None,
        force: bool = False,
    ) -> None:
        """Pre-seeds the bandit arms with canonical prior representations.

        Ensures that warm start immediately routes appropriately (Tier 1 for routine/low-complexity,
        Tier 4 for coding, Tier 5 for reasoning, Tier 6 for frontier multi-domain) instead of
        blindly defaulting to Tier 6 on unpulled ties. Seeds any arm with 0 pulls (or all if force=True).
        """
        try:
            from .features import feature_extractor
        except ImportError:
            return

        # Ensure arms exist for active models if provided
        if active_models:
            with self._lock:
                for m in active_models:
                    if m.tier != "analyzer":
                        self.get_or_create_arm(m.model_id)

        canonical_samples = [
            (
                "Hello! How are you doing today?",
                {"tier_1": 0.88, "tier_2": 0.80, "tier_3": 0.65, "tier_4": 0.40, "tier_5": 0.35, "tier_6": 0.40},
            ),
            (
                "What is a simple definition of photosynthesis?",
                {"tier_1": 0.85, "tier_2": 0.82, "tier_3": 0.75, "tier_4": 0.50, "tier_5": 0.45, "tier_6": 0.50},
            ),
            (
                "Tell me a short joke or humorous observation",
                {"tier_1": 0.82, "tier_2": 0.88, "tier_3": 0.70, "tier_4": 0.45, "tier_5": 0.40, "tier_6": 0.45},
            ),
            (
                "Write a Python function to perform quicksort with comprehensive unit tests and type annotations",
                {"tier_4": 0.94, "tier_6": 0.82, "tier_5": 0.70, "tier_3": 0.65, "tier_2": 0.40, "tier_1": 0.30},
            ),
            (
                "Implement a binary search tree in C++ with memory management and insert/search methods",
                {"tier_4": 0.93, "tier_6": 0.85, "tier_5": 0.72, "tier_3": 0.60, "tier_2": 0.35, "tier_1": 0.25},
            ),
            (
                "Prove that the square root of 2 is irrational using proof by contradiction step by step",
                {"tier_5": 0.96, "tier_6": 0.88, "tier_4": 0.65, "tier_3": 0.60, "tier_2": 0.40, "tier_1": 0.25},
            ),
            (
                "Analyze the Byzantine Generals Problem in distributed consensus under asynchronous networks",
                {"tier_5": 0.95, "tier_6": 0.90, "tier_4": 0.70, "tier_3": 0.65, "tier_2": 0.45, "tier_1": 0.30},
            ),
            (
                "Design a global multi-region active-active cloud architecture balancing Paxos consistency, latency, and disaster recovery",
                {"tier_6": 0.96, "tier_5": 0.88, "tier_4": 0.78, "tier_3": 0.65, "tier_2": 0.50, "tier_1": 0.25},
            ),
        ]

        with self._lock:
            arms_to_seed = {
                arm_id: arm
                for arm_id, arm in self.arms.items()
                if force or arm.pull_count == 0
            }
            if not arms_to_seed:
                return

            for text, tier_rewards in canonical_samples:
                x_vec = feature_extractor.extract(text)
                for arm_id, arm in arms_to_seed.items():
                    for t_name, reward in tier_rewards.items():
                        clean_arm = arm_id.lower().replace("-", "_")
                        pattern = rf"(?<![a-zA-Z0-9]){re.escape(t_name.lower().replace('-', '_'))}(?![a-zA-Z0-9])"
                        if re.search(pattern, clean_arm):
                            arm.update(x_vec, reward)

    def update(self, model_id: str, x_t: np.ndarray, reward: float) -> None:
        """Updates the disjoint bandit arm associated with model_id."""
        arm = self.get_or_create_arm(model_id)
        arm.update(x_t, reward)

    def save_state(self, db_path: Optional[Union[str, os.PathLike]] = None) -> None:
        """Persists all bandit arm matrices and counters to SQLite or JSON.

        Args:
            db_path: Path to database or JSON file. If None, uses settings.database_path.
        """
        if (db_path is not None and str(db_path) == ":memory:") or (
            db_path is None and str(settings.database_path) == ":memory:"
        ):
            return

        target_path = Path(db_path if db_path is not None else settings.database_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        str_path = str(target_path)

        if str_path.endswith(".json"):
            # JSON format serialization
            data = {}
            with self._lock:
                for mid, arm in self.arms.items():
                    with arm._lock:
                        data[mid] = {
                            "model_id": arm.model_id,
                            "d": arm.d,
                            "alpha": arm.alpha,
                            "lambda_prior": arm.lambda_prior,
                            "arm_epoch": arm.arm_epoch,
                            "pull_count": arm.pull_count,
                            "total_reward": arm.total_reward,
                            "A": arm.A.tolist(),
                            "b": arm.b.tolist(),
                            "V": arm.V.tolist(),
                        }
            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return

        # SQLite format serialization with explicit IEEE 754 little-endian (<f8) BLOBs
        with self._lock:
            with sqlite3.connect(str_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS bandit_arms (
                        model_id TEXT PRIMARY KEY,
                        d INTEGER NOT NULL,
                        alpha REAL NOT NULL,
                        pull_count INTEGER NOT NULL,
                        total_reward REAL NOT NULL,
                        A BLOB NOT NULL,
                        b BLOB NOT NULL,
                        V BLOB NOT NULL,
                        arm_epoch INTEGER DEFAULT 1,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                # Verify column arm_epoch exists in table
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(bandit_arms)")
                cols = [c[1] for c in cursor.fetchall()]
                if "arm_epoch" not in cols:
                    try:
                        conn.execute("ALTER TABLE bandit_arms ADD COLUMN arm_epoch INTEGER DEFAULT 1")
                    except Exception:
                        pass

                for mid, arm in self.arms.items():
                    with arm._lock:
                        a_blob = arm.A.astype("<f8").tobytes()
                        b_blob = arm.b.astype("<f8").tobytes()
                        v_blob = arm.V.astype("<f8").tobytes()
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO bandit_arms 
                            (model_id, d, alpha, pull_count, total_reward, A, b, V, arm_epoch, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                            """,
                            (
                                arm.model_id,
                                arm.d,
                                arm.alpha,
                                arm.pull_count,
                                arm.total_reward,
                                a_blob,
                                b_blob,
                                v_blob,
                                arm.arm_epoch,
                            ),
                        )
                conn.commit()

    def load_state(self, db_path: Optional[Union[str, os.PathLike]] = None) -> None:
        """Loads bandit arm matrices and counters from SQLite or JSON.

        Args:
            db_path: Path to database or JSON file. If None, uses settings.database_path.
        """
        if (db_path is not None and str(db_path) == ":memory:") or (
            db_path is None and str(settings.database_path) == ":memory:"
        ):
            return

        target_path = Path(db_path if db_path is not None else settings.database_path)
        if not target_path.exists():
            return

        str_path = str(target_path)
        if str_path.endswith(".json"):
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            with self._lock:
                for mid, arm_data in data.items():
                    arm = self.get_or_create_arm(
                        mid,
                        d=arm_data["d"],
                        alpha=arm_data["alpha"],
                        arm_epoch=arm_data.get("arm_epoch", 1),
                    )
                    with arm._lock:
                        arm.d = arm_data["d"]
                        arm.alpha = arm_data["alpha"]
                        arm.lambda_prior = arm_data.get("lambda_prior", arm.lambda_prior)
                        arm.arm_epoch = arm_data.get("arm_epoch", arm.arm_epoch)
                        arm.pull_count = arm_data["pull_count"]
                        arm.total_reward = arm_data["total_reward"]
                        arm.A = np.array(arm_data["A"], dtype=np.float64).reshape((arm.d, arm.d))
                        arm.b = np.array(arm_data["b"], dtype=np.float64).reshape((arm.d,))
                        arm.V = np.array(arm_data["V"], dtype=np.float64).reshape((arm.d, arm.d))
            return

        # SQLite format loading with explicit endianness and BLOB size validation
        with self._lock:
            with sqlite3.connect(str_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='bandit_arms'"
                )
                if not cursor.fetchone():
                    return
                cursor.execute("PRAGMA table_info(bandit_arms)")
                cols = [c[1] for c in cursor.fetchall()]
                has_epoch = "arm_epoch" in cols

                if has_epoch:
                    cursor.execute(
                        "SELECT model_id, d, alpha, pull_count, total_reward, A, b, V, arm_epoch FROM bandit_arms"
                    )
                else:
                    cursor.execute(
                        "SELECT model_id, d, alpha, pull_count, total_reward, A, b, V FROM bandit_arms"
                    )
                rows = cursor.fetchall()
                for row in rows:
                    if has_epoch:
                        mid, d, alpha, pull_count, total_reward, a_blob, b_blob, v_blob, epoch = row
                    else:
                        mid, d, alpha, pull_count, total_reward, a_blob, b_blob, v_blob = row
                        epoch = 1

                    expected_mat_bytes = d * d * 8
                    expected_vec_bytes = d * 8
                    if (
                        len(a_blob) != expected_mat_bytes
                        or len(v_blob) != expected_mat_bytes
                        or len(b_blob) != expected_vec_bytes
                    ):
                        raise ValueError(
                            f"Corrupted BLOB byte length for arm {mid}: "
                            f"expected ({expected_mat_bytes}, {expected_vec_bytes}, {expected_mat_bytes}), "
                            f"got ({len(a_blob)}, {len(b_blob)}, {len(v_blob)})"
                        )

                    arm = self.get_or_create_arm(mid, d=d, alpha=alpha, arm_epoch=epoch)
                    with arm._lock:
                        arm.d = d
                        arm.alpha = alpha
                        arm.arm_epoch = epoch
                        arm.pull_count = pull_count
                        arm.total_reward = total_reward
                        arm.A = np.frombuffer(a_blob, dtype="<f8").reshape((d, d)).copy()
                        arm.b = np.frombuffer(b_blob, dtype="<f8").reshape((d,)).copy()
                        arm.V = np.frombuffer(v_blob, dtype="<f8").reshape((d, d)).copy()


# Global singleton instance for production routing
linucb_router: LinUCBRouter = LinUCBRouter()
