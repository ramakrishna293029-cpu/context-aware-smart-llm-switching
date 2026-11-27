"""Head-to-head MixLLM-style baseline in the exact same simulator (Task E).

Implements a lightweight online ridge quality + cost predictor with latency
penalty (inspired by MixLLM, Wang et al., NAACL 2025) over the same 10 seeds
(42..51) on both the 100-query primary benchmark and 60-query held-out suite.
"""

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.features import ContextFeatureExtractor
from app.registry import _build_demo_models
from experiments.dataset import PRIMARY_BENCHMARK_QUERIES, HELDOUT_EVALUATION_QUERIES
from experiments.run_experiments import SimulationEnvironment

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_mixllm_style(queries, env, models, ext, seeds, use_fastpath=True):
    rows = []
    for s in seeds:
        np.random.seed(s)
        random.seed(s)
        q_shuf = queries.copy()
        random.Random(s).shuffle(q_shuf)

        d = 16
        # Online ridge predictors for quality and normalized cost per arm (no UCB bonus)
        A_arms = {m.model_id: np.eye(d) for m in models}
        b_qual = {m.model_id: np.zeros(d) for m in models}
        b_cost = {m.model_id: np.zeros(d) for m in models}
        cache = {}
        logs = []

        for q in q_shuf:
            qt = q["query"]
            cat = q["category"]
            if use_fastpath and qt in cache:
                logs.append(cache[qt])
                continue
            if use_fastpath and (cat == "greeting" or (cat == "math" and any(op in qt for op in ["*", "+", "-", "/"]))):
                res = env.step(q, "local-fastpath", is_fastpath=True)
                cache[qt] = res
                logs.append(res)
                continue

            x = ext.extract(qt)
            best_m = None
            best_score = -1e9
            for m in models:
                V = np.linalg.inv(A_arms[m.model_id])
                q_hat = float(np.dot(V @ b_qual[m.model_id], x))
                c_hat = float(np.dot(V @ b_cost[m.model_id], x))
                l_hat = min(1.0, m.expected_latency_ms / 1000.0)
                score = 0.40 * q_hat - 0.30 * c_hat - 0.20 * l_hat + 0.10
                if score > best_score:
                    best_score = score
                    best_m = m

            res = env.step(q, best_m.model_id, is_fastpath=False)
            logs.append(res)
            if use_fastpath:
                cache[qt] = res

            A_arms[best_m.model_id] += np.outer(x, x)
            b_qual[best_m.model_id] += res["syntactic_validity"] * x
            b_cost[best_m.model_id] += min(1.0, res["cost_usd"] / 0.0010) * x

        df_s = pd.DataFrame(logs)
        rows.append({
            "seed": s,
            "cost": df_s["cost_usd"].sum(),
            "p50": df_s["latency_ms"].median(),
            "p95": df_s["latency_ms"].quantile(0.95),
            "syn": df_s["syntactic_validity"].mean(),
            "qual": df_s["independent_quality"].mean(),
        })
    df_r = pd.DataFrame(rows)
    return {
        "cost_mean": float(df_r["cost"].mean()),
        "cost_std": float(df_r["cost"].std()),
        "p50_mean": float(df_r["p50"].mean()),
        "p50_std": float(df_r["p50"].std()),
        "p95_mean": float(df_r["p95"].mean()),
        "syn_mean": float(df_r["syn"].mean()),
        "syn_std": float(df_r["syn"].std()),
        "qual_mean": float(df_r["qual"].mean()),
        "qual_std": float(df_r["qual"].std()),
    }


if __name__ == "__main__":
    models = [m for m in _build_demo_models() if m.tier != "analyzer"]
    env = SimulationEnvironment(models, c_ref=0.0010, l_ref=1000.0)
    ext = ContextFeatureExtractor()
    seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

    prim = run_mixllm_style(PRIMARY_BENCHMARK_QUERIES, env, models, ext, seeds, use_fastpath=True)
    held = run_mixllm_style(HELDOUT_EVALUATION_QUERIES, env, models, ext, seeds, use_fastpath=True)
    out = {"primary": prim, "heldout": held}
    (RESULTS_DIR / "mixllm_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("MixLLM-Style Primary:", prim)
    print("MixLLM-Style Heldout:", held)
