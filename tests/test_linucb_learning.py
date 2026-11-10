"""Regression test: LinUCB Learning Dynamics and Sublinear Regret.

Verifies that the LinUCB contextual bandit achieves sublinear cumulative regret
on a controlled synthetic Bernoulli environment where arm 2 is optimal.
"""

import numpy as np
import pytest

from backend.app.linucb import LinUCBArm, LinUCBRouter


def test_linucb_sublinear_cumulative_regret():
    """Simulates 500 rounds on a 6-arm synthetic Bernoulli environment.

    Arm 2 has the highest true expected reward (p=0.85).
    Other arms have baseline expected reward (p=0.20).
    Verifies that:
      1. Cumulative regret grows sublinearly (average regret decreases over time).
      2. Late-stage rounds pull the optimal arm far more frequently than early rounds.
      3. Total cumulative regret is bounded well below the linear random-choice regret.
    """
    np.random.seed(42)
    d = 16
    n_arms = 6
    best_arm_idx = 2
    steps = 500

    arms = [LinUCBArm(f"arm_{i}", d=d, alpha=0.3) for i in range(n_arms)]

    pull_counts = [0] * n_arms
    regrets = []
    cum_regret = 0.0

    for t in range(steps):
        # 16-D feature vector with constant signal in dimension 0 and small Gaussian noise
        x = np.zeros(d, dtype=np.float64)
        x[0] = 1.0
        x[1:] = np.random.randn(d - 1) * 0.05
        x = x / np.linalg.norm(x)

        scores = [arm.get_score(x).ucb_score for arm in arms]
        chosen = int(np.argmax(scores))
        pull_counts[chosen] += 1

        # Bernoulli reward
        p = 0.85 if chosen == best_arm_idx else 0.20
        reward = 1.0 if np.random.rand() < p else 0.0
        arms[chosen].update(x, reward)

        instant_regret = 0.85 - p
        cum_regret += instant_regret
        regrets.append(cum_regret)

    # 1. Total pulls of optimal arm 2 should dominate the 500 rounds (>60% of total pulls)
    assert pull_counts[best_arm_idx] >= 300, (
        f"Optimal arm {best_arm_idx} was only pulled {pull_counts[best_arm_idx]} times out of {steps}"
    )

    # 2. Average regret in late rounds (last 200) must be lower than in early rounds (first 100)
    early_avg_regret = regrets[99] / 100.0
    late_avg_regret = (regrets[-1] - regrets[299]) / 200.0
    assert late_avg_regret <= early_avg_regret, (
        f"Regret did not decrease: early={early_avg_regret:.4f}, late={late_avg_regret:.4f}"
    )

    # 3. Linear regret under uniform random selection would be ~ 500 * (0.85 - (0.85 + 5*0.20)/6) ~ 270.8
    # Sublinear LinUCB regret must be far below 100.
    assert cum_regret < 60.0, f"Cumulative regret {cum_regret} exceeded sublinear threshold 60.0"


def test_linucb_router_learning_adaptation():
    """Verifies that LinUCBRouter updates parameters and adapts model ranking when feedback is applied."""
    router = LinUCBRouter(d=16, alpha=0.5)
    from backend.app.registry import registry
    models = registry.available()[:4]
    assert len(models) >= 2

    x = np.ones(16, dtype=np.float64) / 4.0

    # Before update, get initial decision
    initial_decision = router.route(x, models)
    initial_scores = {m: initial_decision.scores[m.model_id].ucb_score for m in models}

    # Repeatedly reinforce the lowest-scoring model with high reward
    lowest_model = min(models, key=lambda m: initial_scores[m])
    for _ in range(20):
        router.update(lowest_model.model_id, x, reward=1.0)

    # After update, the reinforced model should have significantly higher expected reward and UCB score
    new_decision = router.route(x, models)
    reinforced_score = new_decision.scores[lowest_model.model_id]

    assert reinforced_score.expected_reward > initial_decision.scores[lowest_model.model_id].expected_reward
    assert reinforced_score.pull_count == 20
