"""Load testing script for Context-Aware Smart LLM Switching Gateway.

Tests 1, 10, and 50 concurrent users with mixed cache-hit and cache-miss prompts.
Reports requests/sec, p50/p95/p99 latency, and error rate.
Can test either against a live running server or directly against FastAPI ASGI app via httpx.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np

# Mute noisy httpx and backend request logs during load test
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("uvicorn").setLevel(logging.WARNING)

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Mixed prompts: 50% frequent/cache-hit candidates, 50% diverse cache-miss
CACHE_HIT_PROMPTS = [
    "hello",
    "hi there",
    "What is 25 * 4?",
    "Summarize semantic caching in 2 bullet points.",
    "What is the capital of France?",
    "Explain the difference between TCP and UDP in one sentence.",
]

CACHE_MISS_PROMPTS = [
    "Write a thread-safe LRU cache in Python with TTL expiration.",
    "Design a distributed message queue with Raft consensus.",
    "Prove that sqrt(2) is irrational and explain algebraic implications.",
    "Write a recursive binary search in C++ with boundary checks.",
    "Compare relational databases with document stores for high write throughput.",
    "Implement Dijkstra's shortest path algorithm in Python with a min-heap.",
    "Explain how transformer self-attention handles sequence dependencies.",
    "Write an SQL query to calculate rolling 7-day revenue per customer.",
    "How does the Linux kernel handle copy-on-write during fork?",
    "Explain the Byzantine Generals Problem in distributed consensus.",
]

PROMPT_POOL = CACHE_HIT_PROMPTS * 4 + CACHE_MISS_PROMPTS * 2


async def worker(
    user_id: int,
    client: httpx.AsyncClient,
    base_url: str,
    queue: asyncio.Queue,
    results: List[Tuple[float, bool, int, str]],
    stop_event: asyncio.Event,
) -> None:
    """Worker task sending requests and recording latency."""
    headers = {
        "X-Forwarded-For": f"10.0.{user_id // 256}.{(user_id % 254) + 1}",
        "Content-Type": "application/json",
    }
    while not stop_event.is_set():
        try:
            prompt = await asyncio.wait_for(queue.get(), timeout=0.1)
        except asyncio.TimeoutError:
            continue

        t0 = time.perf_counter()
        success = False
        status_code = 0
        err = ""
        try:
            payload = {
                "query": prompt,
                "strategy": "balanced",
                "history": [],
            }
            resp = await client.post(
                f"{base_url}/api/chat",
                json=payload,
                headers=headers,
                timeout=15.0,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            status_code = resp.status_code
            if resp.status_code == 200:
                success = True
            else:
                err = f"HTTP {resp.status_code}: {resp.text[:60]}"
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            err = str(exc)
        finally:
            results.append((lat_ms, success, status_code, err))
            queue.task_done()


async def run_concurrency_test(
    concurrency: int,
    base_url: str,
    total_requests: int = 150,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Dict[str, Any]:
    """Runs load test at specified concurrency level."""
    queue: asyncio.Queue = asyncio.Queue()
    for i in range(total_requests):
        queue.put_nowait(PROMPT_POOL[i % len(PROMPT_POOL)])

    results: List[Tuple[float, bool, int, str]] = []
    stop_event = asyncio.Event()

    limits = httpx.Limits(max_keepalive_connections=concurrency + 10, max_connections=concurrency + 20)
    async with httpx.AsyncClient(base_url=base_url, transport=transport, limits=limits, timeout=20.0) as client:
        # Pre-seed cache with cache-hit prompts
        for p in CACHE_HIT_PROMPTS:
            try:
                await client.post(f"{base_url}/api/chat", json={"query": p, "strategy": "balanced", "history": []})
            except Exception:
                pass

        t_start = time.perf_counter()
        workers = [
            asyncio.create_task(worker(i, client, base_url, queue, results, stop_event))
            for i in range(concurrency)
        ]

        await queue.join()
        stop_event.set()
        await asyncio.gather(*workers, return_exceptions=True)
        t_total = time.perf_counter() - t_start

    # Compute metrics
    latencies = [r[0] for r in results]
    successes = [r for r in results if r[1]]
    failures = [r for r in results if not r[1]]

    lat_arr = np.array(latencies) if latencies else np.array([0.0])
    req_per_sec = len(results) / t_total if t_total > 0 else 0.0
    err_rate = (len(failures) / len(results) * 100.0) if results else 0.0

    return {
        "concurrency": concurrency,
        "total_requests": len(results),
        "successful_requests": len(successes),
        "failed_requests": len(failures),
        "duration_sec": t_total,
        "req_per_sec": req_per_sec,
        "error_rate_pct": err_rate,
        "p50_ms": float(np.percentile(lat_arr, 50)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "p99_ms": float(np.percentile(lat_arr, 99)),
        "mean_ms": float(np.mean(lat_arr)),
        "min_ms": float(np.min(lat_arr)),
        "max_ms": float(np.max(lat_arr)),
    }


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Load test Context-Aware Smart LLM Switcher")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of gateway")
    parser.add_argument("--in-process", action="store_true", help="Use in-process ASGI transport instead of network HTTP")
    args = parser.parse_args()

    transport = None
    base_url = args.url
    if args.in_process:
        from backend.app.main import app
        transport = httpx.ASGITransport(app=app)
        base_url = "http://testserver"

    concurrencies = [1, 10, 50]
    all_results = []

    print("\n=======================================================")
    print("Running Load Test across 1, 10, and 50 Concurrent Users")
    print(f"Target: {base_url} (in_process={args.in_process})")
    print("=======================================================\n")

    for c in concurrencies:
        req_count = 50 if c == 1 else (100 if c == 10 else 150)
        print(f"Testing Concurrency: {c} users ({req_count} requests)...")
        res = await run_concurrency_test(c, base_url, total_requests=req_count, transport=transport)
        all_results.append(res)
        print(f"  -> {res['req_per_sec']:.1f} req/s | p50: {res['p50_ms']:.1f}ms | p95: {res['p95_ms']:.1f}ms | err: {res['error_rate_pct']:.1f}%\n")

    # Format Markdown Table
    headers = ["Concurrency", "Requests", "Req/sec", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Error Rate"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["-" * 13, "-" * 10, "-" * 11, "-" * 10, "-" * 10, "-" * 10, "-" * 12]) + "|")
    for r in all_results:
        print(
            f"| {r['concurrency']:<11} | {r['total_requests']:<8} | {r['req_per_sec']:>9.1f} | "
            f"{r['p50_ms']:>8.1f} | {r['p95_ms']:>8.1f} | {r['p99_ms']:>8.1f} | {r['error_rate_pct']:>10.1f}% |"
        )


if __name__ == "__main__":
    asyncio.run(main())
