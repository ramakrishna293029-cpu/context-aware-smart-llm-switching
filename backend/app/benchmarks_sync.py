"""Multi-Source External Benchmark Fetcher & Ingestion Service.

Ingests, normalizes, and stores real-world benchmark metrics across:
- Artificial Analysis v2 (/language/models & /data/llms/models dual-envelope, performance_v3 / performance)
- LiveBench (constants.js date discovery, table_<date>.csv, categories_<date>.json)
- SWE-bench Verified (verified == True / split == 'verified', warning == None, resolve_rate)
- Aider Leaderboard (polyglot_leaderboard.yml multi-row max(pass_rate_2) aggregation)
- EvalPlus (results.json humaneval+ / mbpp+ pass@1)
- LMArena (Chatbot Arena offset += 100 pagination)
- EQ-Bench & LiteLLM (best-effort optional / fallback feeds)

Enforces:
- Backend-only outbound fetching (CSP connect-src 'self' strictness)
- Artificial Analysis 100 req/24h quota window in external_feed_quota, 401/403 excluded
- Manual sync >= 60.0s cooldown per active tracker (SyncCooldownError)
- Single-source fault isolation via asyncio.gather(return_exceptions=True)
- Tracked asyncio background tasks with graceful shutdown cancellation
"""

from __future__ import annotations

import asyncio
import csv
from dataclasses import dataclass
import io
import json
import logging
import math
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
import yaml

from . import model_matcher
from . import tracker as tracker_mod
from .config import settings

logger = logging.getLogger(__name__)

# TTL & Quota Constants
FEED_FRESH_TTL_SECONDS: float = 21600.0  # 6 hours
FEED_STALE_TTL_SECONDS: float = 259200.0  # 72 hours
MANUAL_SYNC_COOLDOWN_SECONDS: float = 60.0  # 60 seconds
AA_MAX_REQUESTS_PER_WINDOW: int = 100  # 100 req / 24h
AA_WINDOW_SECONDS: float = 86400.0  # 24 hours (rolling window)

ALL_SOURCES: tuple[str, ...] = (
    "artificial_analysis",
    "livebench",
    "swe_bench",
    "aider",
    "evalplus",
    "lmarena",
    "eq_bench",
    "litellm",
)

# External Feed URLs
AA_API_BASE_URL: str = "https://artificialanalysis.ai/api/v2"
LIVEBENCH_CONSTANTS_URL: str = (
    "https://raw.githubusercontent.com/LiveBench/livebench.github.io/main/src/lib/constants.js"
)
LIVEBENCH_DATA_BASE_URL: str = (
    "https://raw.githubusercontent.com/LiveBench/livebench.github.io/main/data"
)
SWEBENCH_VERIFIED_URL: str = (
    "https://raw.githubusercontent.com/swe-bench/experiments/main/evaluation/verified/results/results.json"
)
AIDER_LEADERBOARD_URL: str = (
    "https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml"
)
EVALPLUS_RESULTS_URL: str = (
    "https://raw.githubusercontent.com/evalplus/evalplus.github.io/main/results.json"
)
LMARENA_LEADERBOARD_URL: str = "https://lmarena.ai/api/leaderboard"
EQ_BENCH_URL: str = (
    "https://raw.githubusercontent.com/EQ-bench/EQ-Bench/main/data/results.json"
)
LITELLM_MODELS_URL: str = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)


class SyncCooldownError(Exception):
    """Raised when manual benchmark sync is invoked within the cooldown window."""

    def __init__(self, retry_after_s: float, message: Optional[str] = None):
        self.retry_after_s = retry_after_s
        super().__init__(
            message or f"Manual benchmark sync cooldown active. Retry in {retry_after_s:.1f}s"
        )


@dataclass
class NormalizedBenchmarkRecord:
    source: str
    external_id: str
    normalized_key: str
    metrics: Dict[str, Any]
    benchmark_date: Optional[str]
    fetched_at: float


# Module-level tracking and concurrency state
_background_tasks: set[asyncio.Task] = set()
_last_manual_sync_by_tracker: dict[int, float] = {}
_sync_in_progress: dict[int, float] = {}
_sync_lock = threading.Lock()


def reset_benchmarks_state() -> None:
    """Resets in-memory state and background tasks for clean test isolation."""
    with _sync_lock:
        _last_manual_sync_by_tracker.clear()
        _sync_in_progress.clear()
        _background_tasks.clear()


def _get_active_tracker() -> Any:
    """Dynamically resolves the active tracker instance across packaging and test roots."""
    for mod_name in ("app.tracker", "backend.app.tracker"):
        mod = sys.modules.get(mod_name)
        if mod and hasattr(mod, "tracker") and mod.tracker is not None:
            val = getattr(mod.tracker, "_db_path", None)
            if val is not None and str(val) == ":memory:":
                return mod.tracker

    t = getattr(tracker_mod, "tracker", None)
    if t is not None:
        return t

    for mod_name in ("app.tracker", "backend.app.tracker"):
        mod = sys.modules.get(mod_name)
        if mod and hasattr(mod, "tracker") and mod.tracker is not None:
            return mod.tracker
    raise RuntimeError("No active Tracker instance found")


async def cancel_benchmark_tasks() -> None:
    """Gracefully cancels all active benchmark tasks on FastAPI shutdown."""
    tasks_to_cancel = [t for t in list(_background_tasks) if not t.done()]
    for task in tasks_to_cancel:
        task.cancel()
    if tasks_to_cancel:
        await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
    _background_tasks.clear()


# ---------------------------------------------------------------------------
# Quota Management in `external_feed_quota`
# ---------------------------------------------------------------------------
def check_feed_quota(source: str) -> bool:
    """Checks whether the external source has quota remaining in its active window."""
    tracker = _get_active_tracker()
    now = time.time()
    try:
        with tracker._lock, tracker._connect() as conn:
            row = conn.execute(
                "SELECT window_start, request_count FROM external_feed_quota WHERE source = ?",
                (source,),
            ).fetchone()
            if not row:
                return True
            window_start, count = row[0], row[1]
            # If window expired (>= 24 hours), quota resets
            if (now - window_start) >= AA_WINDOW_SECONDS:
                return True
            if source == "artificial_analysis" and count >= AA_MAX_REQUESTS_PER_WINDOW:
                return False
            return True
    except Exception as e:
        logger.warning(f"Error checking quota for source '{source}': {e}")
        return True


def record_feed_attempt(
    source: str,
    success: bool,
    status: str,
    count_increment: int = 1,
) -> None:
    """Updates the external feed quota record in SQLite."""
    tracker = _get_active_tracker()
    now = time.time()
    try:
        with tracker._lock, tracker._connect() as conn:
            row = conn.execute(
                "SELECT window_start, request_count, last_success_at FROM external_feed_quota WHERE source = ?",
                (source,),
            ).fetchone()
            if not row:
                conn.execute(
                    """
                    INSERT INTO external_feed_quota
                    (source, window_start, request_count, last_attempt_at, last_success_at, last_status)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source,
                        now,
                        count_increment,
                        now,
                        now if success else None,
                        status,
                    ),
                )
            else:
                window_start, count, prev_success = row[0], row[1], row[2]
                if (now - window_start) >= AA_WINDOW_SECONDS:
                    # Window reset
                    new_start = now
                    new_count = count_increment
                else:
                    new_start = window_start
                    new_count = count + count_increment
                new_success = now if success else prev_success
                conn.execute(
                    """
                    UPDATE external_feed_quota
                    SET window_start = ?, request_count = ?, last_attempt_at = ?, last_success_at = ?, last_status = ?
                    WHERE source = ?
                    """,
                    (new_start, new_count, now, new_success, status, source),
                )
    except Exception as e:
        logger.warning(f"Error recording feed attempt for source '{source}': {e}")


def get_feed_status(source: str) -> Dict[str, Any]:
    """Returns the current quota, timestamp, and status info for a source."""
    tracker = _get_active_tracker()
    now = time.time()
    try:
        with tracker._lock, tracker._connect() as conn:
            row = conn.execute(
                """
                SELECT window_start, request_count, last_attempt_at, last_success_at, last_status
                FROM external_feed_quota WHERE source = ?
                """,
                (source,),
            ).fetchone()
            if row:
                window_start, count, last_attempt, last_success, last_status = (
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                )
                # Check if window expired
                if (now - window_start) >= AA_WINDOW_SECONDS:
                    count = 0
                return {
                    "source": source,
                    "window_start": window_start,
                    "request_count": count,
                    "last_attempt_at": last_attempt,
                    "last_success_at": last_success,
                    "last_status": last_status,
                }
    except Exception as e:
        logger.warning(f"Error getting feed status for source '{source}': {e}")

    return {
        "source": source,
        "window_start": None,
        "request_count": 0,
        "last_attempt_at": None,
        "last_success_at": None,
        "last_status": "never_run",
    }


# ---------------------------------------------------------------------------
# Individual Source Fetchers
# ---------------------------------------------------------------------------
async def fetch_artificial_analysis(
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Fetches Artificial Analysis v2 benchmark metrics with dual-envelope parsing.

    Skips cleanly with status='missing_api_key' when unkeyed (0 HTTP calls, 0 quota increments).
    Tracks 24h rolling quota (100 req/24h) and excludes 401/403 responses from quota consumption.
    """
    source = "artificial_analysis"
    resolved_key = (api_key or getattr(settings, "artificial_analysis_api_key", "") or "").strip()

    if not resolved_key:
        record_feed_attempt(source, success=False, status="missing_api_key", count_increment=0)
        return []

    if not check_feed_quota(source):
        record_feed_attempt(source, success=False, status="quota_exceeded", count_increment=0)
        return []

    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "x-api-key": resolved_key,
        "User-Agent": "ContextRoute-BenchmarkSync/1.0",
    }

    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=15.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    try:
        # Support dual endpoints: /data/llms/models and /language/models
        urls_to_try = [
            f"{AA_API_BASE_URL}/data/llms/models",
            f"{AA_API_BASE_URL}/language/models",
        ]
        resp: Optional[httpx.Response] = None
        for url in urls_to_try:
            try:
                r = await client.get(url, headers=headers)
                if r.status_code in (401, 403):
                    # 401/403: Do NOT increment quota counter
                    record_feed_attempt(source, success=False, status="unauthorized", count_increment=0)
                    return []
                if r.status_code == 200:
                    resp = r
                    break
            except Exception as e:
                logger.warning(f"Error fetching AA url '{url}': {e}")

        if resp is None or resp.status_code != 200:
            status_desc = f"http_{resp.status_code}" if resp else "request_failed"
            record_feed_attempt(source, success=False, status=status_desc, count_increment=1)
            return []

        # Successful fetch: increment quota by 1
        record_feed_attempt(source, success=True, status="ok", count_increment=1)

        data = resp.json()
        items = []
        if isinstance(data, dict):
            items = data.get("data") or data.get("models") or []
        elif isinstance(data, list):
            items = data

        now = time.time()
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_id = str(
                item.get("id") or item.get("model_id") or item.get("name") or item.get("slug") or ""
            ).strip()
            if not raw_id:
                continue

            perf = item.get("performance_v3") or item.get("performance") or {}
            metrics: Dict[str, Any] = {}
            if isinstance(perf, dict):
                for k, v in perf.items():
                    if isinstance(v, (int, float)):
                        metrics[k] = float(v)
            # Also extract direct fields if top-level
            for k in ("coding", "math", "reasoning", "quality_index", "arena_elo", "latency_ttft_ms", "output_speed"):
                if k not in metrics and k in item and isinstance(item[k], (int, float)):
                    metrics[k] = float(item[k])

            b_date = item.get("benchmark_date") or item.get("date")
            norm_key = model_matcher.normalize_model_id(raw_id)

            records.append(
                NormalizedBenchmarkRecord(
                    source=source,
                    external_id=raw_id,
                    normalized_key=norm_key,
                    metrics=metrics,
                    benchmark_date=str(b_date) if b_date else None,
                    fetched_at=now,
                )
            )
    except Exception as e:
        logger.error(f"Failed to fetch Artificial Analysis benchmarks: {e}")
        record_feed_attempt(source, success=False, status="error", count_increment=1)
    finally:
        if should_close_client:
            await client.aclose()

    return records


async def fetch_livebench(
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Fetches LiveBench release date from constants.js (NOT api.github.com), then parses CSV + categories JSON."""
    source = "livebench"
    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=15.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    try:
        # Step 1: Fetch constants.js directly
        resp_const = await client.get(
            LIVEBENCH_CONSTANTS_URL,
            headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
        )
        if resp_const.status_code != 200:
            record_feed_attempt(source, success=False, status=f"http_{resp_const.status_code}")
            return []

        const_text = resp_const.text
        dates = re.findall(r"['\"](\d{4}-\d{2}-\d{2})['\"]", const_text)
        if not dates:
            dates = re.findall(r"(\d{4}-\d{2}-\d{2})", const_text)
        active_date = sorted(dates)[-1] if dates else "2024-11-25"

        # Step 2: Fetch table_<date>.csv and categories_<date>.json
        csv_urls = [
            f"{LIVEBENCH_DATA_BASE_URL}/table_{active_date}.csv",
            f"https://raw.githubusercontent.com/LiveBench/livebench.github.io/main/table_{active_date}.csv",
        ]
        csv_resp: Optional[httpx.Response] = None
        for url in csv_urls:
            r = await client.get(url, headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"})
            if r.status_code == 200:
                csv_resp = r
                break

        if csv_resp is None or csv_resp.status_code != 200:
            record_feed_attempt(source, success=False, status="csv_not_found")
            return []

        # Categories JSON fetch and parse
        cat_url = f"{LIVEBENCH_DATA_BASE_URL}/categories_{active_date}.json"
        categories_map: Dict[str, Any] = {}
        try:
            cat_resp = await client.get(
                cat_url,
                headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
            )
            if cat_resp.status_code == 200:
                cat_data = cat_resp.json()
                if isinstance(cat_data, dict):
                    categories_map = cat_data
        except Exception as e:
            logger.debug(f"LiveBench categories fetch omitted: {e}")

        now = time.time()
        reader = csv.DictReader(io.StringIO(csv_resp.text))
        for row in reader:
            model_id = (row.get("Model") or row.get("model") or row.get("Name") or "").strip()
            if not model_id:
                continue

            metrics: Dict[str, Any] = {}
            for col, val in row.items():
                if not col:
                    continue
                col_key = col.strip().lower().replace(" ", "_")
                if col_key in ("model", "name"):
                    continue
                try:
                    metrics[col_key] = float(val)
                except (ValueError, TypeError):
                    pass

            if categories_map:
                metrics["categories"] = categories_map

            norm_key = model_matcher.normalize_model_id(model_id)
            records.append(
                NormalizedBenchmarkRecord(
                    source=source,
                    external_id=model_id,
                    normalized_key=norm_key,
                    metrics=metrics,
                    benchmark_date=active_date,
                    fetched_at=now,
                )
            )

        record_feed_attempt(source, success=True, status="ok")
    except Exception as e:
        logger.error(f"Failed to fetch LiveBench: {e}")
        record_feed_attempt(source, success=False, status="error")
    finally:
        if should_close_client:
            await client.aclose()

    return records


async def fetch_swe_bench(
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Fetches SWE-bench Verified results, filtering strictly for split == 'verified' and warning is None."""
    source = "swe_bench"
    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=15.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    try:
        resp = await client.get(
            SWEBENCH_VERIFIED_URL,
            headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
        )
        if resp.status_code != 200:
            record_feed_attempt(source, success=False, status=f"http_{resp.status_code}")
            return []

        data = resp.json()
        items = []
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("results") or data.get("verified") or list(data.values())

        now = time.time()
        for item in items:
            if not isinstance(item, dict):
                continue

            # Strict filter: split == "verified" / verified is True, and warning is None
            split_val = str(item.get("split", "")).lower()
            is_verified = item.get("verified") is True or split_val == "verified"
            warning_val = item.get("warning")

            if not is_verified or (warning_val is not None and str(warning_val).strip() != ""):
                continue

            model_id = str(item.get("model") or item.get("name") or "").strip()
            if not model_id:
                continue

            resolve_rate: Optional[float] = None
            for rate_key in ("resolve_rate", "resolved_rate", "pass_rate", "score"):
                if rate_key in item and isinstance(item[rate_key], (int, float)):
                    resolve_rate = float(item[rate_key])
                    break

            if resolve_rate is None and "resolved" in item and "total" in item:
                try:
                    resolve_rate = (float(item["resolved"]) / float(item["total"])) * 100.0
                except (ValueError, ZeroDivisionError):
                    pass

            metrics: Dict[str, Any] = {}
            if resolve_rate is not None:
                metrics["resolve_rate"] = resolve_rate
            if "resolved" in item and isinstance(item["resolved"], (int, float)):
                metrics["resolved"] = int(item["resolved"])
            if "total" in item and isinstance(item["total"], (int, float)):
                metrics["total"] = int(item["total"])

            b_date = item.get("date") or item.get("benchmark_date")
            norm_key = model_matcher.normalize_model_id(model_id)

            records.append(
                NormalizedBenchmarkRecord(
                    source=source,
                    external_id=model_id,
                    normalized_key=norm_key,
                    metrics=metrics,
                    benchmark_date=str(b_date) if b_date else None,
                    fetched_at=now,
                )
            )

        record_feed_attempt(source, success=True, status="ok")
    except Exception as e:
        logger.error(f"Failed to fetch SWE-bench: {e}")
        record_feed_attempt(source, success=False, status="error")
    finally:
        if should_close_client:
            await client.aclose()

    return records


async def fetch_aider(
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Fetches official Aider polyglot YAML and aggregates multi-row runs per model via max(pass_rate_2)."""
    source = "aider"
    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=15.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    try:
        resp = await client.get(
            AIDER_LEADERBOARD_URL,
            headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
        )
        if resp.status_code != 200:
            record_feed_attempt(source, success=False, status=f"http_{resp.status_code}")
            return []

        raw_yaml = resp.text
        data = yaml.safe_load(raw_yaml)
        if not isinstance(data, list):
            data = []

        # Group by model and aggregate max(pass_rate_2)
        model_runs: dict[str, list[dict]] = {}
        for row in data:
            if not isinstance(row, dict):
                continue
            model_name = str(row.get("model") or "").strip()
            if not model_name:
                continue
            if model_name not in model_runs:
                model_runs[model_name] = []
            model_runs[model_name].append(row)

        now = time.time()
        for model_name, runs in model_runs.items():
            max_p2 = 0.0
            latest_date: Optional[str] = None
            for run in runs:
                p2 = run.get("pass_rate_2")
                if p2 is not None:
                    try:
                        val = float(p2)
                        if val > max_p2:
                            max_p2 = val
                    except (ValueError, TypeError):
                        pass
                d = run.get("date")
                if d:
                    latest_date = str(d)

            metrics = {"pass_rate_2": max_p2}
            norm_key = model_matcher.normalize_model_id(model_name)

            records.append(
                NormalizedBenchmarkRecord(
                    source=source,
                    external_id=model_name,
                    normalized_key=norm_key,
                    metrics=metrics,
                    benchmark_date=latest_date,
                    fetched_at=now,
                )
            )

        record_feed_attempt(source, success=True, status="ok")
    except Exception as e:
        logger.error(f"Failed to fetch Aider leaderboard: {e}")
        record_feed_attempt(source, success=False, status="error")
    finally:
        if should_close_client:
            await client.aclose()

    return records


async def fetch_evalplus(
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Fetches EvalPlus results extracting HumanEval+ and MBPP+ pass rates."""
    source = "evalplus"
    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=15.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    try:
        resp = await client.get(
            EVALPLUS_RESULTS_URL,
            headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
        )
        if resp.status_code != 200:
            record_feed_attempt(source, success=False, status=f"http_{resp.status_code}")
            return []

        data = resp.json()
        now = time.time()

        # Handle dictionary structure {results: {model: {humaneval+: {pass@1: ...}}}}
        if isinstance(data, dict):
            results_dict = data.get("results")
            if isinstance(results_dict, dict):
                for model_name, scores in results_dict.items():
                    if not isinstance(scores, dict):
                        continue
                    metrics: Dict[str, Any] = {}

                    # Extract HumanEval and MBPP pass@1
                    he_plus = scores.get("humaneval+")
                    if isinstance(he_plus, dict) and "pass@1" in he_plus:
                        metrics["humaneval_plus"] = float(he_plus["pass@1"])
                    elif isinstance(he_plus, (int, float)):
                        metrics["humaneval_plus"] = float(he_plus)

                    mb_plus = scores.get("mbpp+")
                    if isinstance(mb_plus, dict) and "pass@1" in mb_plus:
                        metrics["mbpp_plus"] = float(mb_plus["pass@1"])
                    elif isinstance(mb_plus, (int, float)):
                        metrics["mbpp_plus"] = float(mb_plus)

                    he_base = scores.get("humaneval")
                    if isinstance(he_base, dict) and "pass@1" in he_base:
                        metrics["humaneval_base"] = float(he_base["pass@1"])
                    elif isinstance(he_base, (int, float)):
                        metrics["humaneval_base"] = float(he_base)

                    mb_base = scores.get("mbpp")
                    if isinstance(mb_base, dict) and "pass@1" in mb_base:
                        metrics["mbpp_base"] = float(mb_base["pass@1"])
                    elif isinstance(mb_base, (int, float)):
                        metrics["mbpp_base"] = float(mb_base)

                    norm_key = model_matcher.normalize_model_id(model_name)
                    records.append(
                        NormalizedBenchmarkRecord(
                            source=source,
                            external_id=model_name,
                            normalized_key=norm_key,
                            metrics=metrics,
                            benchmark_date=None,
                            fetched_at=now,
                        )
                    )
            elif isinstance(data.get("results"), list):
                data = data["results"]

        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                model_name = str(item.get("model") or item.get("name") or "").strip()
                if not model_name:
                    continue
                metrics = {}
                for k in ("humaneval+", "mbpp+", "humaneval", "mbpp"):
                    if k in item and isinstance(item[k], (int, float)):
                        norm_k = k.replace("+", "_plus").replace("-", "_")
                        metrics[norm_k] = float(item[k])
                norm_key = model_matcher.normalize_model_id(model_name)
                records.append(
                    NormalizedBenchmarkRecord(
                        source=source,
                        external_id=model_name,
                        normalized_key=norm_key,
                        metrics=metrics,
                        benchmark_date=None,
                        fetched_at=now,
                    )
                )

        record_feed_attempt(source, success=True, status="ok")
    except Exception as e:
        logger.error(f"Failed to fetch EvalPlus: {e}")
        record_feed_attempt(source, success=False, status="error")
    finally:
        if should_close_client:
            await client.aclose()

    return records


async def fetch_lmarena(
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Fetches Chatbot Arena (LMArena) leaderboard with pagination (offset += 100 up to cap)."""
    source = "lmarena"
    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=15.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    max_records_cap = 500
    page_size = 100
    offset = 0

    try:
        now = time.time()
        while len(records) < max_records_cap:
            resp = await client.get(
                LMARENA_LEADERBOARD_URL,
                params={"offset": offset, "limit": page_size},
                headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
            )
            if resp.status_code != 200:
                if offset == 0:
                    record_feed_attempt(source, success=False, status=f"http_{resp.status_code}")
                break

            data = resp.json()
            items = []
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                items = data.get("data") or data.get("leaderboard") or data.get("models") or []

            if not items:
                break

            for item in items:
                if not isinstance(item, dict):
                    continue
                model_name = str(item.get("model") or item.get("name") or "").strip()
                if not model_name:
                    continue

                metrics: Dict[str, Any] = {}
                for k, v in item.items():
                    if k in ("model", "name"):
                        continue
                    if isinstance(v, (int, float)):
                        metrics[k] = float(v)

                norm_key = model_matcher.normalize_model_id(model_name)
                records.append(
                    NormalizedBenchmarkRecord(
                        source=source,
                        external_id=model_name,
                        normalized_key=norm_key,
                        metrics=metrics,
                        benchmark_date=None,
                        fetched_at=now,
                    )
                )

            if len(items) < page_size:
                # Reached end of pagination
                break

            offset += page_size

        record_feed_attempt(source, success=True, status="ok")
    except Exception as e:
        logger.error(f"Failed to fetch LMArena: {e}")
        record_feed_attempt(source, success=False, status="error")
    finally:
        if should_close_client:
            await client.aclose()

    return records


async def fetch_eq_bench(
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Best-effort optional fetcher for EQ-Bench emotional intelligence benchmark."""
    source = "eq_bench"
    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=10.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    try:
        resp = await client.get(
            EQ_BENCH_URL,
            headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
        )
        if resp.status_code == 200:
            data = resp.json()
            items = data if isinstance(data, list) else data.get("results", [])
            now = time.time()
            for item in items:
                if not isinstance(item, dict):
                    continue
                model_id = str(item.get("model") or item.get("name") or "").strip()
                if not model_id:
                    continue
                metrics = {
                    k: float(v)
                    for k, v in item.items()
                    if isinstance(v, (int, float)) and k not in ("model", "name")
                }
                norm_key = model_matcher.normalize_model_id(model_id)
                records.append(
                    NormalizedBenchmarkRecord(
                        source=source,
                        external_id=model_id,
                        normalized_key=norm_key,
                        metrics=metrics,
                        benchmark_date=None,
                        fetched_at=now,
                    )
                )
            record_feed_attempt(source, success=True, status="ok")
        else:
            record_feed_attempt(source, success=False, status=f"http_{resp.status_code}")
    except Exception as e:
        logger.debug(f"Optional EQ-Bench fetch omitted: {e}")
        record_feed_attempt(source, success=False, status="omitted")
    finally:
        if should_close_client:
            await client.aclose()
    return records


async def fetch_litellm(
    client: Optional[httpx.AsyncClient] = None,
) -> List[NormalizedBenchmarkRecord]:
    """Best-effort optional fetcher for LiteLLM metadata and capabilities fallback."""
    source = "litellm"
    should_close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=10.0)
        should_close_client = True

    records: List[NormalizedBenchmarkRecord] = []
    try:
        resp = await client.get(
            LITELLM_MODELS_URL,
            headers={"User-Agent": "ContextRoute-BenchmarkSync/1.0"},
        )
        if resp.status_code == 200:
            data = resp.json()
            now = time.time()
            if isinstance(data, dict):
                for model_id, info in data.items():
                    if not isinstance(info, dict) or model_id == "sample_spec":
                        continue
                    metrics: Dict[str, Any] = {}
                    for k in ("max_tokens", "max_input_tokens", "max_output_tokens", "input_cost_per_token", "output_cost_per_token"):
                        if k in info and isinstance(info[k], (int, float)):
                            metrics[k] = float(info[k])
                    norm_key = model_matcher.normalize_model_id(model_id)
                    records.append(
                        NormalizedBenchmarkRecord(
                            source=source,
                            external_id=model_id,
                            normalized_key=norm_key,
                            metrics=metrics,
                            benchmark_date=None,
                            fetched_at=now,
                        )
                    )
            record_feed_attempt(source, success=True, status="ok")
        else:
            record_feed_attempt(source, success=False, status=f"http_{resp.status_code}")
    except Exception as e:
        logger.debug(f"Optional LiteLLM fetch omitted: {e}")
        record_feed_attempt(source, success=False, status="omitted")
    finally:
        if should_close_client:
            await client.aclose()
    return records


# ---------------------------------------------------------------------------
# Storage & Retrieval Operations
# ---------------------------------------------------------------------------
def upsert_benchmark_records(records: List[NormalizedBenchmarkRecord]) -> int:
    """Inserts or updates benchmark records in the external_benchmarks SQLite table."""
    if not records:
        return 0

    tracker = _get_active_tracker()
    rows = [
        (
            r.source,
            r.external_id,
            r.normalized_key,
            json.dumps(r.metrics),
            r.benchmark_date,
            r.fetched_at,
        )
        for r in records
    ]

    with tracker._lock, tracker._connect() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO external_benchmarks
            (source, external_id, normalized_key, payload_json, benchmark_date, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def load_benchmarks_for_model(normalized_key: str) -> List[NormalizedBenchmarkRecord]:
    """Queries external_benchmarks matching the canonical normalized model key."""
    tracker = _get_active_tracker()
    records: List[NormalizedBenchmarkRecord] = []
    with tracker._lock, tracker._connect() as conn:
        cursor = conn.execute(
            """
            SELECT source, external_id, normalized_key, payload_json, benchmark_date, fetched_at
            FROM external_benchmarks
            WHERE normalized_key = ?
            """,
            (normalized_key,),
        )
        for row in cursor.fetchall():
            source, external_id, norm_key, payload_json, b_date, fetched_at = (
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                row[5],
            )
            try:
                metrics = json.loads(payload_json)
            except Exception:
                metrics = {}
            records.append(
                NormalizedBenchmarkRecord(
                    source=source,
                    external_id=external_id,
                    normalized_key=norm_key,
                    metrics=metrics,
                    benchmark_date=b_date,
                    fetched_at=fetched_at,
                )
            )
    return records


def load_all_benchmark_records() -> List[NormalizedBenchmarkRecord]:
    """Queries all ingested benchmark records across all sources."""
    tracker = _get_active_tracker()
    records: List[NormalizedBenchmarkRecord] = []
    with tracker._lock, tracker._connect() as conn:
        cursor = conn.execute(
            """
            SELECT source, external_id, normalized_key, payload_json, benchmark_date, fetched_at
            FROM external_benchmarks
            """
        )
        for row in cursor.fetchall():
            source, external_id, norm_key, payload_json, b_date, fetched_at = (
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                row[5],
            )
            try:
                metrics = json.loads(payload_json)
            except Exception:
                metrics = {}
            records.append(
                NormalizedBenchmarkRecord(
                    source=source,
                    external_id=external_id,
                    normalized_key=norm_key,
                    metrics=metrics,
                    benchmark_date=b_date,
                    fetched_at=fetched_at,
                )
            )
    return records


# ---------------------------------------------------------------------------
# High-Level Orchestration & Cooldown
# ---------------------------------------------------------------------------
async def sync_all_benchmarks(
    force_refresh: bool = False,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Runs benchmark source fetchers with fault isolation via asyncio.gather(return_exceptions=True).

    When force_refresh=False, sources whose last_success_at is within FEED_FRESH_TTL_SECONDS are skipped as 'fresh'.
    Shares a single httpx.AsyncClient across all active fetchers when client is not passed.
    A failure in any individual source does NOT abort or corrupt other sources.
    """
    tracker = _get_active_tracker()
    now_wall = time.time()

    # Pre-count existing records by source in DB for cached status reporting
    counts_by_source: Dict[str, int] = {}
    try:
        with tracker._lock, tracker._connect() as conn:
            cursor = conn.execute(
                "SELECT source, COUNT(*) FROM external_benchmarks GROUP BY source"
            )
            for src, count in cursor.fetchall():
                counts_by_source[src] = count
    except Exception as e:
        logger.warning(f"Error querying benchmark counts before sync: {e}")

    sources_to_fetch: List[str] = []
    sources_summary: Dict[str, Any] = {}

    for src in ALL_SOURCES:
        if not force_refresh:
            feed_info = get_feed_status(src)
            last_success = feed_info.get("last_success_at")
            if (
                last_success is not None
                and (now_wall - last_success) < FEED_FRESH_TTL_SECONDS
            ):
                # Fresh cache! Skip fetching
                sources_summary[src] = {
                    "status": "fresh",
                    "count": counts_by_source.get(src, 0),
                    "cached": True,
                }
                continue
        sources_to_fetch.append(src)

    total_upserted = 0
    if not sources_to_fetch:
        return {
            "status": "ok",
            "timestamp": now_wall,
            "sources": sources_summary,
            "total_upserted": total_upserted,
        }

    # Open single shared httpx.AsyncClient for all fetchers if client was not passed
    should_close_client = False
    shared_client = client
    if shared_client is None:
        shared_client = httpx.AsyncClient(timeout=15.0)
        should_close_client = True

    try:
        # Build coroutines only for sources that need fetching, passing shared_client
        task_factories = {
            "artificial_analysis": lambda: fetch_artificial_analysis(client=shared_client),
            "livebench": lambda: fetch_livebench(client=shared_client),
            "swe_bench": lambda: fetch_swe_bench(client=shared_client),
            "aider": lambda: fetch_aider(client=shared_client),
            "evalplus": lambda: fetch_evalplus(client=shared_client),
            "lmarena": lambda: fetch_lmarena(client=shared_client),
            "eq_bench": lambda: fetch_eq_bench(client=shared_client),
            "litellm": lambda: fetch_litellm(client=shared_client),
        }

        active_names = [s for s in sources_to_fetch if s in task_factories]
        active_coros = [task_factories[s]() for s in active_names]

        results = await asyncio.gather(*active_coros, return_exceptions=True)

        for name, res in zip(active_names, results):
            if isinstance(res, Exception):
                logger.error(f"Benchmark source '{name}' failed during sync: {res}")
                sources_summary[name] = {"status": "error", "error": str(res), "count": 0}
            elif isinstance(res, list):
                count = len(res)
                if count > 0:
                    upsert_benchmark_records(res)
                    total_upserted += count
                    source_status = "ok"
                else:
                    feed_status = get_feed_status(name).get("last_status")
                    source_status = (
                        feed_status if feed_status and feed_status != "never_run" else "ok"
                    )

                sources_summary[name] = {
                    "status": source_status,
                    "count": count,
                }
            else:
                sources_summary[name] = {"status": "unknown", "count": 0}
    finally:
        if should_close_client and shared_client is not None:
            await shared_client.aclose()

    return {
        "status": "ok",
        "timestamp": time.time(),
        "sources": sources_summary,
        "total_upserted": total_upserted,
    }


async def sync_all_benchmarks_manual(
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Manually triggers benchmark sync, strictly enforcing the 60s cooldown per active tracker.

    Guards against TOCTOU race conditions via _sync_in_progress tracking.
    """
    tracker = _get_active_tracker()
    tracker_id = id(tracker)
    now_mono = time.monotonic()

    with _sync_lock:
        if tracker_id in _sync_in_progress:
            in_progress_start = _sync_in_progress[tracker_id]
            elapsed = now_mono - in_progress_start
            remaining = max(1.0, MANUAL_SYNC_COOLDOWN_SECONDS - elapsed)
            raise SyncCooldownError(
                retry_after_s=remaining,
                message=f"Manual benchmark sync already in progress. Retry in {remaining:.1f}s",
            )

        last_sync = _last_manual_sync_by_tracker.get(tracker_id)
        if last_sync is not None:
            elapsed = now_mono - last_sync
            if elapsed < MANUAL_SYNC_COOLDOWN_SECONDS:
                remaining = MANUAL_SYNC_COOLDOWN_SECONDS - elapsed
                raise SyncCooldownError(retry_after_s=remaining)

        _sync_in_progress[tracker_id] = now_mono

    try:
        res = await sync_all_benchmarks(force_refresh=True, client=client)
        with _sync_lock:
            _last_manual_sync_by_tracker[tracker_id] = time.monotonic()
        return res
    finally:
        with _sync_lock:
            _sync_in_progress.pop(tracker_id, None)


def get_sources_summary() -> List[Dict[str, Any]]:
    """Returns status, model count, and quota status for each benchmark source."""
    tracker = _get_active_tracker()
    summary: List[Dict[str, Any]] = []

    counts_by_source: Dict[str, int] = {}
    try:
        with tracker._lock, tracker._connect() as conn:
            cursor = conn.execute("SELECT source, COUNT(*) FROM external_benchmarks GROUP BY source")
            for src, count in cursor.fetchall():
                counts_by_source[src] = count
    except Exception as e:
        logger.warning(f"Error querying benchmark record counts: {e}")

    for source in ALL_SOURCES:
        feed_info = get_feed_status(source)
        summary.append(
            {
                "source": source,
                "record_count": counts_by_source.get(source, 0),
                "last_attempt_at": feed_info.get("last_attempt_at"),
                "last_success_at": feed_info.get("last_success_at"),
                "status": feed_info.get("last_status", "never_run"),
                "request_count_24h": feed_info.get("request_count", 0),
            }
        )
    return summary
