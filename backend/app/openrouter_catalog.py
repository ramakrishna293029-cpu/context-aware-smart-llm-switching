"""OpenRouter SWR Catalog Proxy, Pricing Cache, and Telemetry Service.

Handles:
- Stale-While-Revalidate (SWR) caching with Dual-TTL:
    - Fresh TTL: 6 hours (21600s) -> serves DB cache, no background fetch.
    - Stale TTL: 72 hours (259200s) -> serves DB cache, spawns tracked background refresh.
    - Expired (>72h) or Empty -> awaits coalesced upstream fetch; offline seed fallback if unreachable.
- Single-flight coalescing: N concurrent catalog requests trigger 1 outbound HTTP call.
- Manual sync with >= 60.0s cooldown and SyncCooldownError.
- Normalization: per-Mtok pricing, dynamic-pricing meta-router detection ("-1"),
  top_provider null-safety, and expiration_date deprecation warnings.
- Telemetry: OpenRouter /api/v1/key (primary) + /api/v1/credits (secondary, non-fatal 403)
  and generation telemetry proxy.
- Thread-safe & :memory: tracker isolation compatible with tests and production.
"""

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import weakref

import httpx

from . import tracker as tracker_mod
from .config import settings

logger = logging.getLogger(__name__)

# TTL & Cooldown Constants
FRESH_TTL_SECONDS: float = 21600.0  # 6 hours
STALE_TTL_SECONDS: float = 259200.0  # 72 hours
MANUAL_SYNC_COOLDOWN_SECONDS: float = 60.0  # 60 seconds

SEED_PATH = Path(__file__).resolve().parent / "data" / "seed_catalog.json"


class SyncCooldownError(Exception):
    """Raised when manual catalog sync is invoked within the cooldown window."""

    def __init__(self, retry_after_s: float, message: Optional[str] = None):
        self.retry_after_s = retry_after_s
        super().__init__(
            message or f"Manual sync cooldown active. Retry in {retry_after_s:.1f}s"
        )


# Module-level concurrency, tracking, and cache state
_background_tasks: set[asyncio.Task] = set()
_background_refresh_tasks: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[bool, asyncio.Task]
] = weakref.WeakKeyDictionary()
_cache_lock = threading.Lock()
_inflight_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)
_inflight_tasks: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[bool, asyncio.Task]
] = weakref.WeakKeyDictionary()

_last_manual_sync_time: Optional[float] = None
_last_manual_sync_by_tracker: dict[int, float] = {}

_catalog_map_cache: Optional[Dict[str, dict]] = None
_cached_tracker_id: Optional[int] = None


def _get_inflight_lock(loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
    """Returns or creates the single-flight asyncio.Lock bound to the given loop."""
    lock = _inflight_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _inflight_locks[loop] = lock
    return lock


def _get_inflight_tasks(
    loop: asyncio.AbstractEventLoop,
) -> dict[bool, asyncio.Task]:
    """Returns or creates the single-flight tasks dictionary bound to the given loop."""
    tasks = _inflight_tasks.get(loop)
    if tasks is None:
        tasks = {}
        _inflight_tasks[loop] = tasks
    return tasks


def reset_catalog_state() -> None:
    """Resets in-memory caches, background tasks, and cooldown timestamps for testing."""
    global _last_manual_sync_time, _catalog_map_cache, _cached_tracker_id
    with _cache_lock:
        _catalog_map_cache = None
        _cached_tracker_id = None
    _last_manual_sync_time = None
    _last_manual_sync_by_tracker.clear()
    _background_tasks.clear()
    _background_refresh_tasks.clear()
    _inflight_locks.clear()
    _inflight_tasks.clear()


def _get_active_tracker() -> Any:
    """Dynamically resolves the active tracker instance across packaging and test roots."""
    # 1. Prefer in-memory test tracker in sys.modules
    for mod_name in ("app.tracker", "backend.app.tracker"):
        mod = sys.modules.get(mod_name)
        if mod and hasattr(mod, "tracker") and mod.tracker is not None:
            val = getattr(mod.tracker, "_db_path", None)
            if val is not None and str(val) == ":memory:":
                return mod.tracker
    # 2. Check relative module tracker_mod
    t = getattr(tracker_mod, "tracker", None)
    if t is not None:
        return t
    # 3. Fallback to any module in sys.modules
    for mod_name in ("app.tracker", "backend.app.tracker"):
        mod = sys.modules.get(mod_name)
        if mod and hasattr(mod, "tracker") and mod.tracker is not None:
            return mod.tracker
    raise RuntimeError("No active Tracker instance found")


async def cancel_background_tasks() -> None:
    """Gracefully cancels all active background catalog and inflight tasks on FastAPI shutdown."""
    tasks_to_cancel: list[asyncio.Task] = []

    # 1. Collect background tasks
    for task in list(_background_tasks):
        if not task.done():
            tasks_to_cancel.append(task)
    _background_tasks.clear()

    # 2. Collect inflight fetch tasks across all loops
    for loop, tasks_map in list(_inflight_tasks.items()):
        for task in list(tasks_map.values()):
            if not task.done():
                tasks_to_cancel.append(task)
        tasks_map.clear()
    _inflight_tasks.clear()

    # 3. Clear background refresh tracking map
    for loop, tasks_map in list(_background_refresh_tasks.items()):
        for task in list(tasks_map.values()):
            if not task.done() and task not in tasks_to_cancel:
                tasks_to_cancel.append(task)
        tasks_map.clear()
    _background_refresh_tasks.clear()

    if not tasks_to_cancel:
        return

    for task in tasks_to_cancel:
        task.cancel()

    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    loop_tasks = [t for t in tasks_to_cancel if current_loop is None or t.get_loop() is current_loop]
    if loop_tasks:
        await asyncio.gather(*loop_tasks, return_exceptions=True)
    logger.info(f"All {len(tasks_to_cancel)} OpenRouter catalog background/inflight tasks cancelled cleanly.")


def _make_http_client() -> httpx.AsyncClient:
    """Factory for HTTP client, hookable by tests."""
    return httpx.AsyncClient(timeout=15.0)


def _build_url(path: str) -> str:
    """Builds a fully-qualified OpenRouter endpoint URL from settings."""
    base = settings.openrouter_base_url.rstrip("/")
    path = path.lstrip("/")
    if path.startswith("api/v1/") and (base.endswith("/api/v1") or base.endswith("/v1")):
        path = path[len("api/v1/"):]
    return f"{base}/{path}"


def _evaluate_deprecation(expiration_date: Optional[str]) -> Tuple[bool, Optional[str]]:
    """Evaluates whether an expiration_date is past or imminent (within 30 days)."""
    if not expiration_date:
        return False, None
    try:
        clean_date = expiration_date.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(clean_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        diff_s = (dt - now).total_seconds()
        if diff_s <= 0:
            return True, f"Model expired on {expiration_date}"
        elif diff_s <= 30 * 86400:
            return False, f"Model scheduled for deprecation on {expiration_date} (within 30 days)"
        return False, None
    except Exception:
        return False, None


def normalize_openrouter_model(raw: dict) -> dict:
    """Normalizes raw OpenRouter /api/v1/models JSON entry to ContextRoute schema."""
    model_id = str(raw.get("id") or raw.get("model_id") or "").strip()
    canonical_slug = raw.get("canonical_slug")
    hugging_face_id = raw.get("hugging_face_id")
    name = str(raw.get("name") or model_id).strip()
    context_length = raw.get("context_length")

    top_provider = raw.get("top_provider")
    max_completion_tokens = (
        top_provider.get("max_completion_tokens")
        if isinstance(top_provider, dict)
        else None
    )

    pricing = raw.get("pricing") or {}
    prompt_p = pricing.get("prompt")
    comp_p = pricing.get("completion")

    is_dynamic = False
    is_neg = False
    try:
        if prompt_p is not None and float(prompt_p) < 0:
            is_neg = True
        if comp_p is not None and float(comp_p) < 0:
            is_neg = True
    except (ValueError, TypeError):
        pass

    if model_id == "openrouter/auto" or is_neg:
        pricing_dynamic = True
        is_meta_router = True
        is_free = False
        input_price_per_mtok = None
        output_price_per_mtok = None
    else:
        pricing_dynamic = False
        is_meta_router = False
        try:
            input_price_per_mtok = float(prompt_p) * 1_000_000 if prompt_p is not None else None
        except (ValueError, TypeError):
            input_price_per_mtok = None
        try:
            output_price_per_mtok = float(comp_p) * 1_000_000 if comp_p is not None else None
        except (ValueError, TypeError):
            output_price_per_mtok = None

        is_free = (
            not pricing_dynamic
            and input_price_per_mtok == 0.0
            and output_price_per_mtok == 0.0
        )

    supported_params = set(raw.get("supported_parameters") or [])
    supports_tools = bool(supported_params.intersection({"tools", "tool_choice"}))
    supports_reasoning = bool(
        supported_params.intersection({"reasoning", "include_reasoning", "reasoning_effort"})
    )

    expiration_date = raw.get("expiration_date")
    is_deprecated, deprecation_warning = _evaluate_deprecation(expiration_date)

    fetched_at = float(raw.get("fetched_at") or time.time())

    return {
        "model_id": model_id,
        "canonical_slug": canonical_slug,
        "hugging_face_id": hugging_face_id,
        "name": name,
        "context_length": context_length,
        "max_completion_tokens": max_completion_tokens,
        "input_price_per_mtok": input_price_per_mtok,
        "output_price_per_mtok": output_price_per_mtok,
        "pricing_dynamic": pricing_dynamic,
        "is_free": is_free,
        "is_meta_router": is_meta_router,
        "supports_tools": supports_tools,
        "supports_reasoning": supports_reasoning,
        "expiration_date": expiration_date,
        "is_deprecated": is_deprecated,
        "deprecation_warning": deprecation_warning,
        "raw_json": json.dumps(raw),
        "fetched_at": fetched_at,
    }


def load_seed_catalog() -> List[dict]:
    """Loads bundled offline fallback catalog from seed_catalog.json."""
    if not SEED_PATH.exists():
        logger.warning(f"Seed catalog file missing at {SEED_PATH}")
        return []
    try:
        with open(SEED_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_list = data.get("data", [])
        return [normalize_openrouter_model(m) for m in raw_list]
    except Exception as exc:
        logger.warning(f"Failed to load seed catalog: {exc}")
        return []


def upsert_catalog_models(models: List[dict], fetched_at: Optional[float] = None) -> int:
    """Persists normalized models into external_model_catalog SQLite table."""
    global _catalog_map_cache
    if not models:
        return 0

    now = fetched_at if fetched_at is not None else time.time()
    tracker = _get_active_tracker()

    query = """
    INSERT INTO external_model_catalog (
        model_id, canonical_slug, hugging_face_id, name, context_length,
        max_completion_tokens, input_price_per_mtok, output_price_per_mtok,
        pricing_dynamic, is_free, is_meta_router, supports_tools,
        supports_reasoning, expiration_date, raw_json, fetched_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(model_id) DO UPDATE SET
        canonical_slug=excluded.canonical_slug,
        hugging_face_id=excluded.hugging_face_id,
        name=excluded.name,
        context_length=excluded.context_length,
        max_completion_tokens=excluded.max_completion_tokens,
        input_price_per_mtok=excluded.input_price_per_mtok,
        output_price_per_mtok=excluded.output_price_per_mtok,
        pricing_dynamic=excluded.pricing_dynamic,
        is_free=excluded.is_free,
        is_meta_router=excluded.is_meta_router,
        supports_tools=excluded.supports_tools,
        supports_reasoning=excluded.supports_reasoning,
        expiration_date=excluded.expiration_date,
        raw_json=excluded.raw_json,
        fetched_at=excluded.fetched_at
    """
    rows_data = [
        (
            m["model_id"],
            m.get("canonical_slug"),
            m.get("hugging_face_id"),
            m["name"],
            m.get("context_length"),
            m.get("max_completion_tokens"),
            m.get("input_price_per_mtok"),
            m.get("output_price_per_mtok"),
            1 if m.get("pricing_dynamic") else 0,
            1 if m.get("is_free") else 0,
            1 if m.get("is_meta_router") else 0,
            1 if m.get("supports_tools") else 0,
            1 if m.get("supports_reasoning") else 0,
            m.get("expiration_date"),
            m.get("raw_json") or json.dumps(m),
            now,
        )
        for m in models
        if m.get("model_id")
    ]

    with tracker._lock, tracker._connect() as conn:
        conn.executemany(query, rows_data)

    with _cache_lock:
        _catalog_map_cache = None
        _cached_tracker_id = None
    return len(rows_data)


def load_catalog_from_db() -> Tuple[List[dict], Optional[float]]:
    """Loads normalized catalog records from DB; falls back to seed catalog if empty."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        rows = conn.execute(
            "SELECT * FROM external_model_catalog ORDER BY model_id ASC"
        ).fetchall()

    if not rows:
        return load_seed_catalog(), None

    max_fetched_at = max((r["fetched_at"] for r in rows if r["fetched_at"] is not None), default=None)
    models: List[dict] = []
    for r in rows:
        m = dict(r)
        m["pricing_dynamic"] = bool(m["pricing_dynamic"])
        m["is_free"] = bool(m["is_free"])
        m["is_meta_router"] = bool(m["is_meta_router"])
        m["supports_tools"] = bool(m["supports_tools"])
        m["supports_reasoning"] = bool(m["supports_reasoning"])

        # Re-evaluate deprecation dynamically against current wall-clock
        is_dep, dep_warn = _evaluate_deprecation(m.get("expiration_date"))
        m["is_deprecated"] = is_dep
        m["deprecation_warning"] = dep_warn
        models.append(m)

    return models, max_fetched_at


def get_cached_catalog_map() -> Dict[str, dict]:
    """In-memory price cache helper for registry lookups with auto-invalidation."""
    global _catalog_map_cache, _cached_tracker_id
    tracker = _get_active_tracker()
    tracker_id = id(tracker)

    with _cache_lock:
        if _catalog_map_cache is not None and _cached_tracker_id == tracker_id:
            return _catalog_map_cache

    catalog_map: Dict[str, dict] = {}
    with tracker._lock, tracker._connect() as conn:
        rows = conn.execute(
            "SELECT model_id, canonical_slug, input_price_per_mtok, output_price_per_mtok, context_length FROM external_model_catalog"
        ).fetchall()

    if not rows:
        # DB empty, build map from seed
        seed_models = load_seed_catalog()
        for m in seed_models:
            mid = m["model_id"]
            c_slug = m.get("canonical_slug")
            in_p = m.get("input_price_per_mtok")
            out_p = m.get("output_price_per_mtok")
            ctx = m.get("context_length")
            entry = {
                "input_price_per_mtok": in_p,
                "output_price_per_mtok": out_p,
                "context_length": ctx,
                "model_id": mid,
                "pricing_tuple": (in_p, out_p, ctx),
            }
            if mid:
                catalog_map[mid] = entry
            if c_slug:
                catalog_map[c_slug] = entry
    else:
        for r in rows:
            mid = r["model_id"]
            c_slug = r["canonical_slug"]
            in_p = r["input_price_per_mtok"]
            out_p = r["output_price_per_mtok"]
            ctx = r["context_length"]
            entry = {
                "input_price_per_mtok": in_p,
                "output_price_per_mtok": out_p,
                "context_length": ctx,
                "model_id": mid,
                "pricing_tuple": (in_p, out_p, ctx),
            }
            if mid:
                catalog_map[mid] = entry
            if c_slug:
                catalog_map[c_slug] = entry

    with _cache_lock:
        _catalog_map_cache = catalog_map
        _cached_tracker_id = tracker_id
        return _catalog_map_cache


async def _fetch_upstream_catalog_impl(
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> List[dict]:
    """Underlying HTTP fetch logic querying /models and optionally /models/user."""
    http = client if client is not None else _make_http_client()
    close_client = client is None

    try:
        # 1. Fetch public models
        models_url = _build_url("models")
        resp = await http.get(models_url)
        resp.raise_for_status()
        public_data = resp.json().get("data", [])
        if not isinstance(public_data, list):
            public_data = []

        combined_raw: Dict[str, dict] = {
            m["id"]: m for m in public_data if isinstance(m, dict) and "id" in m
        }

        # 2. If api_key provided, attempt /models/user without wiping on error or empty
        if api_key:
            try:
                user_url = _build_url("models/user")
                user_resp = await http.get(
                    user_url, headers={"Authorization": f"Bearer {api_key}"}
                )
                if user_resp.status_code == 200:
                    user_data = user_resp.json().get("data", [])
                    if isinstance(user_data, list) and len(user_data) > 0:
                        for um in user_data:
                            if isinstance(um, dict) and "id" in um:
                                combined_raw[um["id"]] = um
                else:
                    logger.warning(
                        f"OpenRouter /models/user returned status {user_resp.status_code}; preserving public catalog."
                    )
            except Exception as user_exc:
                logger.warning(
                    f"OpenRouter /models/user fetch non-fatal exception: {user_exc}; preserving public catalog."
                )

        return [normalize_openrouter_model(m) for m in combined_raw.values()]
    finally:
        if close_client:
            await http.aclose()


async def _coalesced_fetch(
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> List[dict]:
    """Single-flight coalesced wrapper ensuring N concurrent calls trigger 1 fetch per loop/key-mode."""
    loop = asyncio.get_running_loop()
    lock = _get_inflight_lock(loop)
    key_mode = bool(api_key)

    async with lock:
        tasks_map = _get_inflight_tasks(loop)
        task = tasks_map.get(key_mode)
        if task is None or task.done() or task.get_loop() is not loop:
            task = loop.create_task(
                _fetch_upstream_catalog_impl(api_key, client)
            )
            tasks_map[key_mode] = task

    try:
        return await task
    finally:
        async with lock:
            tasks_map = _get_inflight_tasks(loop)
            cur = tasks_map.get(key_mode)
            if cur is not None and cur.done():
                tasks_map.pop(key_mode, None)


async def fetch_upstream_catalog(
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> List[dict]:
    """Fetches and normalizes live OpenRouter catalog with single-flight coalescing."""
    return await _coalesced_fetch(api_key=api_key, client=client)


async def _background_refresh(api_key: Optional[str]) -> None:
    """Background revalidation task for stale-while-revalidate."""
    try:
        fresh_models = await _coalesced_fetch(api_key=api_key)
        if fresh_models:
            upsert_catalog_models(fresh_models)
            logger.info(f"SWR background refresh completed: {len(fresh_models)} models upserted.")
    except Exception as exc:
        logger.warning(f"SWR background refresh failed non-fatally: {exc}")


async def get_catalog(
    api_key: Optional[str] = None,
    force_refresh: bool = False,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Retrieves OpenRouter catalog obeying Dual-TTL SWR semantics."""
    now = time.time()
    db_models, max_fetched_at = load_catalog_from_db()

    # Determine state if DB had rows
    has_db_rows = max_fetched_at is not None

    if has_db_rows and not force_refresh:
        age = now - max_fetched_at
        if age < FRESH_TTL_SECONDS:
            return {
                "models": db_models,
                "count": len(db_models),
                "source": "cache",
                "fetched_at": max_fetched_at,
                "stale": False,
                "refreshing": False,
                "warning": None,
            }
        elif age < STALE_TTL_SECONDS:
            # Stale-while-revalidate: spawn single background refresh per loop & auth scope
            loop = asyncio.get_running_loop()
            key_mode = bool(api_key)
            tasks_map = _background_refresh_tasks.get(loop)
            if tasks_map is None:
                tasks_map = {}
                _background_refresh_tasks[loop] = tasks_map

            existing_task = tasks_map.get(key_mode)
            if existing_task is None or existing_task.done():
                task = loop.create_task(_background_refresh(api_key))
                _background_tasks.add(task)
                tasks_map[key_mode] = task

                def _cleanup(t):
                    _background_tasks.discard(t)
                    if tasks_map.get(key_mode) is t:
                        tasks_map.pop(key_mode, None)

                task.add_done_callback(_cleanup)

            return {
                "models": db_models,
                "count": len(db_models),
                "source": "cache",
                "fetched_at": max_fetched_at,
                "stale": True,
                "refreshing": True,
                "warning": None,
            }

    # Expired, forced, or DB empty -> live coalesced fetch
    try:
        fresh_models = await _coalesced_fetch(api_key=api_key, client=client)
        if fresh_models:
            upsert_catalog_models(fresh_models, fetched_at=now)
            return {
                "models": fresh_models,
                "count": len(fresh_models),
                "source": "live",
                "fetched_at": now,
                "stale": False,
                "refreshing": False,
                "warning": None,
            }
    except Exception as exc:
        logger.warning(f"Live catalog fetch failed: {exc}")
        if has_db_rows:
            return {
                "models": db_models,
                "count": len(db_models),
                "source": "stale_fallback",
                "fetched_at": max_fetched_at,
                "stale": True,
                "refreshing": False,
                "warning": f"Upstream fetch failed ({exc}), serving stale cache",
            }
        # Fall back to offline seed catalog
        seed_models = load_seed_catalog()
        return {
            "models": seed_models,
            "count": len(seed_models),
            "source": "seed",
            "fetched_at": None,
            "stale": True,
            "refreshing": False,
            "warning": f"Upstream fetch failed ({exc}), serving offline seed catalog",
        }

    return {
        "models": db_models,
        "count": len(db_models),
        "source": "cache",
        "fetched_at": max_fetched_at,
        "stale": False,
        "refreshing": False,
        "warning": None,
    }


async def sync_catalog_manual(
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Manually triggers catalog sync enforcing MANUAL_SYNC_COOLDOWN_SECONDS."""
    global _last_manual_sync_time
    tracker = _get_active_tracker()
    tracker_id = id(tracker)

    now_mono = time.monotonic()
    last_sync = _last_manual_sync_by_tracker.get(tracker_id)
    if last_sync is None:
        last_sync = _last_manual_sync_time
    if last_sync is not None:
        elapsed = now_mono - last_sync
        if elapsed < MANUAL_SYNC_COOLDOWN_SECONDS:
            remaining = MANUAL_SYNC_COOLDOWN_SECONDS - elapsed
            raise SyncCooldownError(retry_after_s=remaining)

    # Fetch upstream + upsert first (transient failure must NOT lock out retry)
    now_wall = time.time()
    fresh_models = await _coalesced_fetch(api_key=api_key, client=client)
    count = upsert_catalog_models(fresh_models, fetched_at=now_wall)

    # Commit cooldown only after successful completion
    _last_manual_sync_time = now_mono
    _last_manual_sync_by_tracker[tracker_id] = now_mono

    return {
        "count": count,
        "fetched_at": now_wall,
        "source": "live",
    }


async def get_openrouter_credits(
    api_key: str,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Queries /api/v1/key (primary) and /api/v1/credits (secondary, non-fatal 403)."""
    http = client if client is not None else _make_http_client()
    close_client = client is None

    try:
        headers = {"Authorization": f"Bearer {api_key}"}

        # 1. Primary: /key
        key_url = _build_url("key")
        key_resp = await http.get(key_url, headers=headers)
        key_resp.raise_for_status()
        key_payload = key_resp.json().get("data", {})

        label = key_payload.get("label")
        usage = key_payload.get("usage")
        limit = key_payload.get("limit")
        is_free_tier = key_payload.get("is_free_tier", False)
        rate_limit = key_payload.get("rate_limit")

        limit_remaining = None
        if limit is not None and usage is not None:
            try:
                limit_remaining = max(0.0, float(limit) - float(usage))
            except (ValueError, TypeError):
                limit_remaining = None

        # 2. Secondary: /credits (non-fatal on 403 Forbidden)
        credits_status = "ok"
        total_credits = None
        total_usage = None
        try:
            credits_url = _build_url("credits")
            cred_resp = await http.get(credits_url, headers=headers)
            if cred_resp.status_code == 200:
                c_payload = cred_resp.json().get("data", {})
                total_credits = c_payload.get("total_credits")
                total_usage = c_payload.get("total_usage")
            elif cred_resp.status_code == 403:
                credits_status = "forbidden_by_key_scope"
            else:
                credits_status = f"http_{cred_resp.status_code}"
        except Exception as cred_exc:
            logger.warning(f"OpenRouter /credits secondary call exception: {cred_exc}")
            credits_status = "error"

        return {
            "credits_status": credits_status,
            "label": label,
            "usage": usage,
            "limit": limit,
            "limit_remaining": limit_remaining,
            "is_free_tier": is_free_tier,
            "total_credits": total_credits,
            "total_usage": total_usage,
            "rate_limit": rate_limit,
        }
    finally:
        if close_client:
            await http.aclose()


async def get_openrouter_generation(
    generation_id: str,
    api_key: str,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Proxies GET /api/v1/generation?id={generation_id} returning parsed JSON."""
    http = client if client is not None else _make_http_client()
    close_client = client is None

    try:
        url = _build_url(f"generation?id={generation_id}")
        headers = {"Authorization": f"Bearer {api_key}"}
        resp = await http.get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if close_client:
            await http.aclose()
