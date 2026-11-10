"""Pipeline stage profiler for Context-Aware Smart LLM Switching Gateway.

Times each stage of a chat request separately:
1. Request parsing
2. Feature extraction (16D context vector)
3. Semantic-cache lookup
4. LinUCB arm selection
5. Upstream LLM time-to-first-token (TTFT)
6. Upstream LLM total duration
7. Streaming overhead / serialization
8. SQLite telemetry write

Executes 50 requests and computes p50, p95, and p99 per stage.
Clearly separates router overhead from upstream LLM latency.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.adapters.base import LLMResult
from backend.app.adapters.mock import MockAdapter
from backend.app.config import settings
from backend.app.context import build_messages, estimate_tokens
from backend.app.eligibility import eligibility_filter
from backend.app.features import feature_extractor
from backend.app.linucb import linucb_router
from backend.app.pipeline import (
    _completion_key,
    _get_local_decision,
    completion_cache_get,
    completion_cache_put,
    semantic_cache_search,
    persist_outcome,
    build_switch_outcome,
    build_self_outcome,
)
from backend.app.registry import ModelRegistry
from backend.app.schemas import ChatMessage, ChatRequest
from backend.app.tracker import tracker

# 50 realistic prompts: mix of greetings, quick questions, coding, reasoning, math, and repeated prompts
BENCHMARK_PROMPTS = [
    "hello",
    "hi there",
    "What is the capital of France?",
    "Summarize semantic caching in 2 bullet points.",
    "Write a quicksort function in Python.",
    "Explain the difference between TCP and UDP in one sentence.",
    "Prove that sqrt(2) is irrational.",
    "Design a distributed message queue like Kafka.",
    "What is 25 * 4?",
    "Write a thread-safe LRU cache in Python with TTL expiration.",
    "Compare relational databases with document stores for write-heavy workloads.",
    "Implement binary search with recursion in C++.",
    "What is gradient descent?",
    "Write an SQL query to calculate rolling 7-day revenue.",
    "How does Raft consensus elect a leader?",
    "Draft a concise cold email to an enterprise client.",
    "What are the ACID properties in database systems?",
    "Optimize this Python loop for matrix multiplication.",
    "Explain how transformer self-attention works mathematically.",
    "What is Docker and why is it used?",
    # Repeated prompts (to exercise exact/semantic cache hits)
    "hello",
    "Summarize semantic caching in 2 bullet points.",
    "What is the capital of France?",
    "Write a quicksort function in Python.",
    "What is 25 * 4?",
    "Prove that sqrt(2) is irrational.",
    "Write a thread-safe LRU cache in Python with TTL expiration.",
    "Compare relational databases with document stores for write-heavy workloads.",
    "Explain the difference between TCP and UDP in one sentence.",
    "Design a distributed message queue like Kafka.",
    # Additional complex and short queries
    "How does the Linux kernel handle virtual memory paging?",
    "Define polymorphic functions in TypeScript.",
    "Explain Dijkstra's shortest path algorithm time complexity.",
    "What is backpropagation in deep neural networks?",
    "Write an async rate limiter in Python using token bucket algorithm.",
    "What is the CAP theorem?",
    "Why is immutability important in functional programming?",
    "Write a Dockerfile for a FastAPI application.",
    "Explain HTTP/2 multiplexing vs HTTP/1.1 head-of-line blocking.",
    "What is a Bloom filter and what are its trade-offs?",
    "Calculate the derivative of f(x) = x^3 * ln(x).",
    "Write a regex to match valid ISO-8601 timestamps.",
    "Explain consistent hashing in distributed systems.",
    "What is the purpose of an index in SQLite?",
    "Write a unit test with pytest for an API endpoint.",
    "Explain the difference between concurrency and parallelism.",
    "What is the Byzantine Generals Problem?",
    "Write a Python generator for Fibonacci numbers.",
    "How does WebSockets differ from HTTP long-polling?",
    "Summarize the benefits of LinUCB for contextual recommendation.",
]


async def profile_single_request(
    query: str,
    reg: ModelRegistry,
    mock_adapter: MockAdapter,
    is_streaming: bool = False,
) -> Dict[str, float]:
    """Profiles a single request timing each stage with microsecond precision."""
    timings: Dict[str, float] = {}

    # 1. Request parsing & normalization
    t0 = time.perf_counter()
    req = ChatRequest(query=query, strategy="balanced", history=[])
    history = req.history or []
    strategy = req.strategy or "balanced"
    available = reg.available()
    timings["request_parsing_ms"] = (time.perf_counter() - t0) * 1000.0

    # 2. Semantic-cache lookup
    t0 = time.perf_counter()
    cache_key = _completion_key(query, history, strategy, ",".join(m.model_id for m in available))
    cached = completion_cache_get(cache_key)
    if not cached and not history:
        # Pre-extract vector for semantic search if not in exact cache
        q_vec = feature_extractor.extract(query)
        cached = semantic_cache_search(q_vec, strategy=strategy, threshold=0.985)
    timings["semantic_cache_ms"] = (time.perf_counter() - t0) * 1000.0

    # 3. Feature extraction (16D context vector)
    t0 = time.perf_counter()
    decision = _get_local_decision(query, history=history, available=available)
    x_t = feature_extractor.extract(query, history=history if decision.context_required else None)
    timings["feature_extraction_ms"] = (time.perf_counter() - t0) * 1000.0

    # 4. LinUCB arm selection & eligibility filtering
    t0 = time.perf_counter()
    in_tok = estimate_tokens(query)
    out_tok = 512
    candidate_models = [m for m in available if m.tier != "analyzer"] or available
    eligible_set = eligibility_filter.filter(
        models=candidate_models,
        estimated_input_tokens=in_tok,
        estimated_output_tokens=out_tok,
    )
    bandit_decision = linucb_router.route(
        x_t,
        eligible_set.eligible_models,
        strategy=strategy,
        task_type=decision.task_type,
        complexity=decision.complexity,
    )
    primary_model = bandit_decision.selected_model
    timings["linucb_select_ms"] = (time.perf_counter() - t0) * 1000.0

    # 5 & 6. Upstream LLM execution (TTFT and Total duration)
    messages = build_messages(
        history=history,
        query=query,
        max_tokens=primary_model.context_window,
        tier=primary_model.tier,
    )

    t0 = time.perf_counter()
    ttft_time = 0.0
    total_time = 0.0
    text_result = ""

    if decision.answer_mode == "self" and decision.answer:
        # Self-answer mode (instant, no upstream remote call)
        timings["upstream_ttft_ms"] = 0.0
        timings["upstream_total_ms"] = 0.0
        result = LLMResult(
            content=decision.answer,
            text=decision.answer,
            input_tokens=in_tok,
            output_tokens=estimate_tokens(decision.answer),
            latency_ms=0.0,
            ttft_ms=0.0,
        )
        outcome = build_self_outcome(
            decision=decision,
            analyzer_lat=0.0,
            t_start=t0,
            analyzer_cost=0.0,
            reg=reg,
            strategy=strategy,
        )
    else:
        # Measure mock / simulated upstream execution
        stream_chunks = []
        t_call_start = time.perf_counter()
        async for chunk in mock_adapter.stream_chunks(primary_model, messages):
            if not stream_chunks:
                ttft_time = (time.perf_counter() - t_call_start) * 1000.0
            if chunk.text:
                stream_chunks.append(chunk.text)
        total_time = (time.perf_counter() - t_call_start) * 1000.0
        text_result = "".join(stream_chunks) or "Simulated response"

        timings["upstream_ttft_ms"] = ttft_time
        timings["upstream_total_ms"] = total_time

        result = LLMResult(
            content=text_result,
            text=text_result,
            input_tokens=in_tok,
            output_tokens=estimate_tokens(text_result),
            latency_ms=total_time,
            ttft_ms=ttft_time,
        )
        outcome = build_switch_outcome(
            decision=decision,
            routing=None,
            served=primary_model,
            result=result,
            analyzer_lat=0.0,
            gen_lat=total_time,
            t_start=t0,
            ttft_ms=ttft_time,
            analyzer_cost=0.0,
            fallback_used=False,
            fallback_reason=None,
            escalation_used=False,
            escalation_reason=None,
            original_tier=None,
            escalated_tier=None,
            success=True,
            error_text=None,
            reg=reg,
            strategy=strategy,
            routing_lat=timings["linucb_select_ms"],
            verification_lat=0.0,
            retries=0,
        )

    # 7. Streaming overhead & serialization
    t0 = time.perf_counter()
    event_payload = {
        "event": "delta",
        "data": {
            "content": result.text[:64] if result else "",
            "model": primary_model.model_id,
            "tier": primary_model.tier,
        },
    }
    _ = f"data: {json.dumps(event_payload)}\n\n".encode("utf-8")
    timings["streaming_overhead_ms"] = (time.perf_counter() - t0) * 1000.0

    # 8. SQLite write
    t0 = time.perf_counter()
    persist_outcome(query, outcome)
    timings["sqlite_write_ms"] = (time.perf_counter() - t0) * 1000.0

    # Router overhead = total minus upstream LLM time
    timings["router_overhead_ms"] = (
        timings["request_parsing_ms"]
        + timings["feature_extraction_ms"]
        + timings["semantic_cache_ms"]
        + timings["linucb_select_ms"]
        + timings["streaming_overhead_ms"]
        + timings["sqlite_write_ms"]
    )
    timings["total_latency_ms"] = timings["router_overhead_ms"] + timings["upstream_total_ms"]

    return timings


async def run_profiling(n_requests: int = 50) -> Dict[str, Any]:
    """Runs n_requests profiling iterations and aggregates p50/p95/p99 statistics."""
    from backend.app.registry import registry as default_registry

    mock_adapter = MockAdapter()
    reg = default_registry

    # Warm-up call
    _ = await profile_single_request("Warmup query", reg, mock_adapter)

    stage_records: Dict[str, List[float]] = {
        "request_parsing_ms": [],
        "feature_extraction_ms": [],
        "semantic_cache_ms": [],
        "linucb_select_ms": [],
        "upstream_ttft_ms": [],
        "upstream_total_ms": [],
        "streaming_overhead_ms": [],
        "sqlite_write_ms": [],
        "router_overhead_ms": [],
        "total_latency_ms": [],
    }

    print(f"\n=======================================================")
    print(f"Profiling Pipeline Stages: Running {n_requests} Requests")
    print(f"=======================================================\n")

    for i in range(n_requests):
        prompt = BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)]
        t_res = await profile_single_request(prompt, reg, mock_adapter)
        for stage, val in t_res.items():
            stage_records[stage].append(val)

    # Compute p50, p95, p99, mean
    summary: Dict[str, Dict[str, float]] = {}
    for stage, values in stage_records.items():
        arr = np.array(values)
        summary[stage] = {
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "mean": float(np.mean(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return summary


def print_table(summary: Dict[str, Dict[str, float]]) -> str:
    """Formats the profiling summary into a clean markdown table."""
    headers = ["Stage", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Mean (ms)", "Max (ms)"]
    row_fmt = "| {stage:<32} | {p50:>8.3f} | {p95:>8.3f} | {p99:>8.3f} | {mean:>9.3f} | {max_:>8.3f} |"

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["-" * 34, "-" * 10, "-" * 10, "-" * 10, "-" * 11, "-" * 10]) + "|")

    display_names = {
        "request_parsing_ms": "1. Request Parsing",
        "feature_extraction_ms": "2. Feature Extraction (16D)",
        "semantic_cache_ms": "3. Semantic-Cache Lookup",
        "linucb_select_ms": "4. LinUCB Arm Select",
        "upstream_ttft_ms": "5. Upstream LLM TTFT",
        "upstream_total_ms": "6. Upstream LLM Total",
        "streaming_overhead_ms": "7. Streaming Overhead",
        "sqlite_write_ms": "8. SQLite Telemetry Write",
        "router_overhead_ms": "ROUTER OVERHEAD (excl. LLM)",
        "total_latency_ms": "TOTAL END-TO-END",
    }

    for key, label in display_names.items():
        metrics = summary[key]
        lines.append(
            row_fmt.format(
                stage=label,
                p50=metrics["p50"],
                p95=metrics["p95"],
                p99=metrics["p99"],
                mean=metrics["mean"],
                max_=metrics["max"],
            )
        )

    table_str = "\n".join(lines)
    print(table_str)
    return table_str


if __name__ == "__main__":
    summary = asyncio.run(run_profiling(50))
    print_table(summary)
