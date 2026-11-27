"""Live Provider Validation Script for IEEE Paper (Task B).

Runs 100 queries from PRIMARY_BENCHMARK_QUERIES across 3 random seeds (42, 43, 44)
against real Google Gemini and Groq endpoints for:
  - LinUCB-Warm
  - Fixed-T6
  - Static-Rule (Static Heuristic Router)
  - Random

Logs actual prompt/completion token counts, measured USD cost, measured P50/P95
latency, completion rate, and structural quality Q_t via ResponseQualityEvaluator.
"""

import asyncio
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.circuit import ProviderCircuit
from app.config import settings
from app.features import ContextFeatureExtractor
from app.linucb import LinUCBRouter
from app.registry import ModelRegistry, ModelSpec
from app.reward import ResponseQualityEvaluator, RewardCalculator
from experiments.dataset import PRIMARY_BENCHMARK_QUERIES

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


async def call_live_endpoint(
    client: httpx.AsyncClient,
    model: ModelSpec,
    query_text: str,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        if model.provider == "gemini":
            url = f"{model.base_url}/models/{model.endpoint_model}:generateContent?key={model.api_key}"
            payload = {
                "contents": [{"parts": [{"text": query_text}]}],
                "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.0},
            }
            resp = await client.post(url, json=payload)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return {
                    "success": False,
                    "status_code": resp.status_code,
                    "latency_ms": lat_ms,
                    "text": "",
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "error": resp.text[:200],
                }
            data = resp.json()
            cands = data.get("candidates") or []
            text = ""
            if cands:
                parts = cands[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)
            usage = data.get("usageMetadata") or {}
            tin = int(usage.get("promptTokenCount", 0))
            tout = int(usage.get("candidatesTokenCount", 0))
            return {
                "success": bool(text.strip()),
                "status_code": 200,
                "latency_ms": lat_ms,
                "text": text,
                "tokens_in": tin,
                "tokens_out": tout,
                "error": None if text.strip() else "empty_response",
            }
        else:
            url = f"{model.base_url}/chat/completions"
            headers = {"Authorization": f"Bearer {model.api_key}"}
            payload = {
                "model": model.endpoint_model,
                "messages": [{"role": "user", "content": query_text}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
            resp = await client.post(url, headers=headers, json=payload)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return {
                    "success": False,
                    "status_code": resp.status_code,
                    "latency_ms": lat_ms,
                    "text": "",
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "error": resp.text[:200],
                }
            data = resp.json()
            choices = data.get("choices") or []
            text = choices[0].get("message", {}).get("content", "") if choices else ""
            usage = data.get("usage") or {}
            tin = int(usage.get("prompt_tokens", 0))
            tout = int(usage.get("completion_tokens", 0))
            return {
                "success": bool(text.strip()),
                "status_code": 200,
                "latency_ms": lat_ms,
                "text": text,
                "tokens_in": tin,
                "tokens_out": tout,
                "error": None if text.strip() else "empty_response",
            }
    except Exception as exc:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "success": False,
            "status_code": 0,
            "latency_ms": lat_ms,
            "text": "",
            "tokens_in": 0,
            "tokens_out": 0,
            "error": str(exc)[:200],
        }


async def run_live_suite() -> None:
    reg = ModelRegistry.from_settings(settings)
    models = [m for m in reg.all() if m.tier != "analyzer"]
    model_map = {m.tier: m for m in models}

    ext = ContextFeatureExtractor()
    q_eval = ResponseQualityEvaluator()
    rew_calc = RewardCalculator(w_q=0.40, w_c=0.30, w_l=0.20, w_r=0.10, c_max=0.0010, l_max=1000.0)

    policies = ["LinUCB-Warm", "Fixed-T6", "Static-Rule", "Random"]
    seeds = [42, 43, 44]

    step_rows: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=25.0) as client:
        for pol in policies:
            for seed in seeds:
                rng = random.Random(seed)
                queries = PRIMARY_BENCHMARK_QUERIES.copy()
                rng.shuffle(queries)

                circuit = ProviderCircuit(fail_threshold=2, cooldown_s=30.0)
                linucb = LinUCBRouter(d=16, alpha=1.0)
                if pol == "LinUCB-Warm":
                    linucb.warm_start_defaults(models)

                cache: Dict[str, Dict[str, Any]] = {}
                pol_costs, pol_lats, pol_quals, pol_succ = [], [], [], []

                for idx, q in enumerate(queries):
                    q_text = q["query"]
                    cat = q["category"]

                    # Exact cache for routing policies (matching simulator)
                    if pol in ("LinUCB-Warm", "Static-Rule") and q_text in cache:
                        c_item = cache[q_text]
                        pol_costs.append(c_item["cost_usd"])
                        pol_lats.append(0.05)
                        pol_quals.append(c_item["quality"])
                        pol_succ.append(c_item["success"])
                        continue

                    # Local fastpath
                    if pol in ("LinUCB-Warm", "Static-Rule", "Fixed-T6", "Random"):
                        if cat == "greeting" or (cat == "math" and any(op in q_text for op in ["*", "+", "-", "/"])):
                            pol_costs.append(0.0)
                            pol_lats.append(0.05)
                            pol_quals.append(1.0)
                            pol_succ.append(1)
                            step_rows.append({
                                "policy": pol, "seed": seed, "step": idx, "category": cat,
                                "tier": "fastpath", "model": "local-fastpath",
                                "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0,
                                "latency_ms": 0.05, "quality": 1.0, "success": 1, "status_code": 200,
                            })
                            continue

                    eligible = [m for m in models if circuit.allow(m)]
                    if not eligible:
                        eligible = models

                    if pol == "LinUCB-Warm":
                        x_t = ext.extract(q_text)
                        dec = linucb.route(x_t, eligible, task_type=cat)
                        chain = [dec.selected_model] + [m for m in dec.fallback_chain if m.model_id != dec.selected_model.model_id]
                    elif pol == "Fixed-T6":
                        chain = [model_map["tier_6"]]
                    elif pol == "Static-Rule":
                        if cat in ("greeting", "math"):
                            chain = [model_map["tier_1"]]
                        elif cat == "factual":
                            chain = [model_map["tier_3"]]
                        elif cat == "coding":
                            chain = [model_map["tier_4"]]
                        else:
                            chain = [model_map["tier_5"]]
                    else:  # Random
                        chain = [rng.choice(eligible)]

                    total_cost = 0.0
                    total_lat = 0.0
                    final_res = None
                    final_model = chain[0]

                    for cand in chain:
                        if not circuit.allow(cand) and len(chain) > 1:
                            continue
                        res = await call_live_endpoint(client, cand, q_text, max_tokens=512)
                        await asyncio.sleep(0.12)
                        call_cost = (res["tokens_in"] * cand.input_price_per_mtok + res["tokens_out"] * cand.output_price_per_mtok) / 1_000_000.0
                        total_cost += call_cost
                        total_lat += res["latency_ms"]
                        q_score = q_eval.evaluate_quality(q_text, res["text"], success=res["success"], error=res["error"])

                        if pol == "LinUCB-Warm":
                            rew, _ = rew_calc.compute_reward(cost_usd=call_cost, latency_ms=res["latency_ms"], success=res["success"], quality_score=q_score)
                            linucb.get_or_create_arm(cand.model_id).update(x_t, rew)

                        if res["success"]:
                            circuit.success(cand)
                            final_res = res
                            final_model = cand
                            break
                        else:
                            circuit.failure(cand, status_code=res["status_code"])
                            final_res = res
                            final_model = cand

                    succ = 1 if (final_res and final_res["success"]) else 0
                    q_final = q_eval.evaluate_quality(q_text, final_res["text"] if final_res else "", success=bool(succ), error=final_res["error"] if final_res else "no_result")
                    pol_costs.append(total_cost)
                    pol_lats.append(total_lat)
                    pol_quals.append(q_final)
                    pol_succ.append(succ)
                    if succ and pol in ("LinUCB-Warm", "Static-Rule"):
                        cache[q_text] = {"cost_usd": total_cost, "quality": q_final, "success": succ}

                    step_rows.append({
                        "policy": pol, "seed": seed, "step": idx, "category": cat,
                        "tier": final_model.tier, "model": final_model.endpoint_model,
                        "tokens_in": final_res["tokens_in"] if final_res else 0,
                        "tokens_out": final_res["tokens_out"] if final_res else 0,
                        "cost_usd": total_cost, "latency_ms": total_lat,
                        "quality": q_final, "success": succ,
                        "status_code": final_res["status_code"] if final_res else 0,
                    })

                run_rows.append({
                    "policy": pol,
                    "seed": seed,
                    "total_cost_usd": float(np.sum(pol_costs)),
                    "p50_latency_ms": float(np.median(pol_lats)),
                    "p95_latency_ms": float(np.percentile(pol_lats, 95)),
                    "mean_latency_ms": float(np.mean(pol_lats)),
                    "mean_quality": float(np.mean(pol_quals)),
                    "completion_rate_pct": float(np.mean(pol_succ) * 100.0),
                })
                print(f"[LIVE] {pol:12s} seed={seed} cost=${np.sum(pol_costs):.6f} p50={np.median(pol_lats):.1f}ms p95={np.percentile(pol_lats,95):.1f}ms qual={np.mean(pol_quals):.3f} comp={np.mean(pol_succ)*100:.1f}%", flush=True)

    df_steps = pd.DataFrame(step_rows)
    df_runs = pd.DataFrame(run_rows)
    df_steps.to_csv(RESULTS_DIR / "live_validation_steps.csv", index=False)
    df_runs.to_csv(RESULTS_DIR / "live_validation_runs.csv", index=False)

    summary = df_runs.groupby("policy").agg(
        Cost_Mean_USD=("total_cost_usd", "mean"),
        Cost_Std_USD=("total_cost_usd", "std"),
        P50_Latency_ms=("p50_latency_ms", "mean"),
        P95_Latency_ms=("p95_latency_ms", "mean"),
        Quality_Mean=("mean_quality", "mean"),
        Quality_Std=("mean_quality", "std"),
        Completion_Rate_Pct=("completion_rate_pct", "mean"),
    ).reset_index()
    summary.to_csv(RESULTS_DIR / "live_validation_summary.csv", index=False)
    print("\n=== LIVE VALIDATION SUMMARY ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    asyncio.run(run_live_suite())
