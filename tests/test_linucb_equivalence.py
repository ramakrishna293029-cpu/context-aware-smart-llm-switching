"""LinUCB Mathematical Equivalence Regression Test.

Validates that any performance optimization to the contextual bandit (vectorization,
Sherman-Morrison updates, einsum acceleration) yields mathematically equivalent
arm selections (identical decisions) and UCB scores within 1e-9 tolerance of the golden baseline.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from backend.app.linucb import LinUCBRouter
from backend.app.registry import registry as default_registry

GOLDEN_FILE = Path(__file__).parent / "data" / "linucb_golden_200.json"


def test_linucb_equivalence_against_golden():
    assert GOLDEN_FILE.exists(), f"Golden file not found: {GOLDEN_FILE}"

    with open(GOLDEN_FILE, "r") as f:
        golden_records = json.load(f)

    assert len(golden_records) == 200

    models = default_registry.available()
    router = LinUCBRouter(alpha=1.0)
    router.warm_start_defaults(models)

    for record in golden_records:
        step = record["step"]
        x = np.array(record["context"], dtype=np.float64)
        expected_chosen = record["chosen"]
        expected_score = record["ucb_score"]
        expected_all_scores = record["all_scores"]
        reward = record["reward"]

        decision = router.route(x, models, strategy="balanced")
        actual_chosen = decision.selected_model.model_id
        actual_score = float(decision.scores[actual_chosen].ucb_score)

        # 1. Arm decision must be strictly identical
        assert actual_chosen == expected_chosen, (
            f"Step {step}: Arm decision mismatch! Expected {expected_chosen}, got {actual_chosen}"
        )

        # 2. Chosen arm score must be within float tolerance 1e-9
        diff = abs(actual_score - expected_score)
        assert diff < 1e-9, (
            f"Step {step}: UCB score drift {diff:.2e} exceeded 1e-9! Expected {expected_score}, got {actual_score}"
        )

        # 3. All arm scores must be within 1e-9
        for mid, exp_s in expected_all_scores.items():
            act_s = float(decision.scores[mid].ucb_score)
            arm_diff = abs(act_s - exp_s)
            assert arm_diff < 1e-9, (
                f"Step {step}, Arm {mid}: Score drift {arm_diff:.2e} exceeded 1e-9! Expected {exp_s}, got {act_s}"
            )

        # Update arm state
        router.update(actual_chosen, x, reward)
