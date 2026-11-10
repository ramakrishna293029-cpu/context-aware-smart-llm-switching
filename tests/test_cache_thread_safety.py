"""Regression test: Cache Thread Safety and Eviction.

Verifies that concurrent get and put operations on the LRU and semantic caches
execute without race conditions, corrupted state, or runtime errors during eviction.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pytest
import time

from backend.app.pipeline import (
    _COMPLETION_CACHE_MAX,
    clear_completion_cache,
    completion_cache_get,
    completion_cache_put,
    semantic_cache_search,
)


def test_concurrent_lru_cache_operations():
    """Concurrently puts and gets entries beyond capacity to stress LRU eviction."""
    clear_completion_cache()
    num_threads = 20
    ops_per_thread = 50
    errors = []

    def worker(thread_id: int):
        local_errors = []
        vec = np.ones(16, dtype=np.float64) / 4.0
        for i in range(ops_per_thread):
            key = f"thread_{thread_id}_key_{i}"
            payload = {
                "response": f"Response for {key}",
                "model_id": "gemini-tier_1",
                "strategy": "balanced",
                "vector": vec.tolist(),
            }
            try:
                # Put entry
                completion_cache_put(key, payload)
                # Immediate get
                got = completion_cache_get(key)
                if got is not None and not isinstance(got, dict):
                    local_errors.append(f"Corrupted cache payload: {type(got)}")
                # Cross-thread get of arbitrary key
                other_key = f"thread_{(thread_id + 1) % num_threads}_key_{max(0, i - 1)}"
                _ = completion_cache_get(other_key)
            except Exception as e:
                local_errors.append(f"Worker {thread_id} op {i} failed: {type(e).__name__}: {e}")
        return local_errors

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker, t_id) for t_id in range(num_threads)]
        for f in as_completed(futures):
            worker_errors = f.result()
            if worker_errors:
                errors.extend(worker_errors)

    assert len(errors) == 0, f"Encountered cache concurrency errors: {errors[:5]}"

    # Verify that cache size did not grow unbounded beyond max capacity limit
    from backend.app.pipeline import _COMPLETION_CACHE
    assert len(_COMPLETION_CACHE) <= _COMPLETION_CACHE_MAX, (
        f"Cache exceeded max capacity: {len(_COMPLETION_CACHE)} > {_COMPLETION_CACHE_MAX}"
    )


def test_concurrent_semantic_cache_search():
    """Concurrently reads and writes semantic vector entries under active search."""
    clear_completion_cache()
    base_vec = np.zeros(16, dtype=np.float64)
    base_vec[0] = 1.0

    # Seed 10 known entries
    for i in range(10):
        v = base_vec.copy()
        v[1] = i * 0.01
        v = v / np.linalg.norm(v)
        completion_cache_put(
            f"semantic_seed_{i}",
            {
                "response": f"Semantic hit {i}",
                "model_id": "gemini-tier_1",
                "strategy": "balanced",
                "vector": v.tolist(),
            },
        )

    errors = []

    def search_worker(worker_id: int):
        local_errors = []
        for i in range(30):
            query_vec = base_vec.copy()
            query_vec[1] = 0.005
            query_vec = query_vec / np.linalg.norm(query_vec)
            try:
                res = semantic_cache_search(query_vec, strategy="balanced", threshold=0.985)
                # Also mutate cache concurrently
                new_key = f"worker_{worker_id}_mutation_{i}"
                new_vec = np.random.randn(16)
                new_vec /= np.linalg.norm(new_vec)
                completion_cache_put(
                    new_key,
                    {
                        "response": f"Mutated {new_key}",
                        "model_id": "groq-tier_2",
                        "strategy": "balanced",
                        "vector": new_vec.tolist(),
                    },
                )
            except Exception as e:
                local_errors.append(f"Search worker {worker_id} op {i} failed: {type(e).__name__}: {e}")
        return local_errors

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(search_worker, w_id) for w_id in range(10)]
        for f in as_completed(futures):
            worker_errors = f.result()
            if worker_errors:
                errors.extend(worker_errors)

    assert len(errors) == 0, f"Encountered semantic cache concurrency errors: {errors[:5]}"
