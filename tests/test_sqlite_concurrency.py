"""Regression test: SQLite Concurrency and Thread Safety.

Verifies that 50 concurrent writers and readers against the metrics database
execute with zero 'database is locked' errors and zero lost rows.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import pytest
import time

from backend.app.tracker import Tracker


def test_sqlite_50_concurrent_writers_and_readers(tmp_path: Path):
    """Executes 50 concurrent worker threads (25 writers, 25 readers) against Tracker."""
    db_file = tmp_path / "test_concurrency.db"
    tracker = Tracker(db_file)

    num_writers = 25
    writes_per_worker = 10
    num_readers = 25
    reads_per_worker = 10

    total_expected_rows = num_writers * writes_per_worker
    errors = []

    def writer_task(worker_id: int):
        local_errors = []
        for i in range(writes_per_worker):
            try:
                tracker.record_request(
                    query=f"concurrency query worker={worker_id} seq={i}",
                    task_type="general",
                    complexity="low",
                    complexity_score=0.2,
                    analyzer_provider="gemini",
                    analyzer_model="gemini-3.5-flash-lite",
                    analyzer_latency_ms=12.5,
                    analyzer_input_tokens=10,
                    analyzer_output_tokens=5,
                    analyzer_cost=0.00001,
                    target_tier="tier_1",
                    target_provider="gemini",
                    selected_model="gemini-tier_1",
                    selected_provider="gemini",
                    routing_reason="Concurrency test",
                    context_relevant=False,
                    input_tokens=10,
                    output_tokens=20,
                    total_tokens=30,
                    latency_ms=45.0,
                    total_latency_ms=57.5,
                    ttft_ms=25.0,
                    estimated_cost=0.00002,
                    baseline_cost=0.0001,
                    savings_usd=0.00008,
                    savings_percent=80.0,
                    success=True,
                    fallback_used=False,
                )
            except Exception as e:
                local_errors.append(f"Writer-{worker_id}-{i} error: {type(e).__name__}: {e}")
        return local_errors

    def reader_task(worker_id: int):
        local_errors = []
        for i in range(reads_per_worker):
            try:
                # Alternate between dashboard stats and recent requests
                if i % 2 == 0:
                    _ = tracker.dashboard_stats()
                else:
                    _ = tracker.recent_requests(limit=10)
            except Exception as e:
                local_errors.append(f"Reader-{worker_id}-{i} error: {type(e).__name__}: {e}")
        return local_errors

    # Execute all 50 workers concurrently
    with ThreadPoolExecutor(max_workers=50) as executor:
        futures = []
        for w_id in range(num_writers):
            futures.append(executor.submit(writer_task, w_id))
        for r_id in range(num_readers):
            futures.append(executor.submit(reader_task, r_id))

        for f in as_completed(futures):
            worker_errors = f.result()
            if worker_errors:
                errors.extend(worker_errors)

    # 1. Assert zero exceptions during concurrent reads and writes
    assert len(errors) == 0, f"Encountered {len(errors)} concurrency errors: {errors[:5]}"

    # If tracker has a background queue, ensure everything is flushed before count assertion
    if hasattr(tracker, "flush_sync"):
        tracker.flush_sync()

    # 2. Assert zero lost rows: all 250 rows must be present in the database
    with tracker._connect() as conn:
        count = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    assert count == total_expected_rows, (
        f"Row count mismatch: expected {total_expected_rows}, got {count}"
    )
