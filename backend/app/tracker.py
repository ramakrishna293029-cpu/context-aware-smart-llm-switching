"""Performance Tracker: SQLite persistence for requests, telemetry, and metrics."""

import atexit
from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Union

from .config import settings
from .schemas import HistoryRow

MAX_TIERS = 24

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    query TEXT NOT NULL,
    task_type TEXT NOT NULL,
    complexity TEXT NOT NULL,
    complexity_score REAL NOT NULL,
    answer_mode TEXT DEFAULT 'switch',
    analyzer_provider TEXT NOT NULL,
    analyzer_model TEXT NOT NULL,
    analyzer_latency_ms REAL NOT NULL,
    analyzer_input_tokens INTEGER,
    analyzer_output_tokens INTEGER,
    analyzer_cost REAL,
    target_tier TEXT NOT NULL,
    target_provider TEXT NOT NULL,
    selected_model TEXT NOT NULL,
    selected_provider TEXT NOT NULL,
    routing_reason TEXT,
    context_relevant INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER,
    latency_ms REAL NOT NULL,
    total_latency_ms REAL NOT NULL,
    ttft_ms REAL,
    estimated_cost REAL,
    baseline_cost REAL,
    savings_usd REAL,
    savings_percent REAL,
    success INTEGER NOT NULL,
    error TEXT,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    fallback_reason TEXT,
    escalation_used INTEGER NOT NULL DEFAULT 0,
    escalation_reason TEXT,
    original_tier TEXT,
    escalated_tier TEXT,
    required_capability TEXT,
    strategy TEXT,
    feedback INTEGER,
    candidates_json TEXT,
    selected_model_id TEXT,
    arm_epoch INTEGER DEFAULT 1,
    feature_vector TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_time ON requests(timestamp);
CREATE INDEX IF NOT EXISTS idx_requests_model ON requests(selected_model);
CREATE INDEX IF NOT EXISTS idx_requests_mode ON requests(answer_mode);
CREATE INDEX IF NOT EXISTS idx_requests_strategy ON requests(strategy);
CREATE INDEX IF NOT EXISTS idx_requests_time_model ON requests(timestamp, selected_model);

CREATE TABLE IF NOT EXISTS benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    total_queries INTEGER NOT NULL,
    baseline1_cost REAL NOT NULL,
    baseline2_cost REAL NOT NULL,
    smart_cost REAL NOT NULL,
    savings_percent REAL NOT NULL,
    speedup_percent REAL NOT NULL,
    benchmark_json TEXT NOT NULL
);

-- Incremental daily rollup: avoids full-table SUM scans on every budget check.
CREATE TABLE IF NOT EXISTS daily_spend (
    day TEXT PRIMARY KEY,
    requests INTEGER NOT NULL DEFAULT 0,
    spend_usd REAL NOT NULL DEFAULT 0.0
);

-- Persisted EWMA latency profile across restarts.
CREATE TABLE IF NOT EXISTS model_latency_profiles (
    model_id TEXT PRIMARY KEY,
    ewma_latency_ms REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    last_updated REAL NOT NULL
);

-- Dynamic response model tier definitions
CREATE TABLE IF NOT EXISTS tier_definitions (
    tier_id TEXT PRIMARY KEY,
    tier_order INTEGER NOT NULL,
    display_label TEXT NOT NULL,
    custom_alias TEXT,
    provider TEXT NOT NULL,
    endpoint_model TEXT NOT NULL,
    fallback_model TEXT,
    specialty_focus TEXT NOT NULL DEFAULT 'auto',
    arm_epoch INTEGER NOT NULL DEFAULT 1,
    is_enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tier_definitions_order ON tier_definitions(tier_order);

-- Conversation sticky session pins
CREATE TABLE IF NOT EXISTS conversation_pins (
    conversation_id TEXT PRIMARY KEY,
    tier_id TEXT NOT NULL,
    model_key TEXT NOT NULL,
    arm_epoch INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

-- External OpenRouter model catalog snapshot
CREATE TABLE IF NOT EXISTS external_model_catalog (
    model_id TEXT PRIMARY KEY,
    canonical_slug TEXT,
    hugging_face_id TEXT,
    name TEXT NOT NULL,
    context_length INTEGER,
    max_completion_tokens INTEGER,
    input_price_per_mtok REAL,
    output_price_per_mtok REAL,
    pricing_dynamic INTEGER NOT NULL DEFAULT 0,
    is_free INTEGER NOT NULL DEFAULT 0,
    is_meta_router INTEGER NOT NULL DEFAULT 0,
    supports_tools INTEGER NOT NULL DEFAULT 0,
    supports_reasoning INTEGER NOT NULL DEFAULT 0,
    expiration_date TEXT,
    raw_json TEXT NOT NULL,
    fetched_at REAL NOT NULL
);

-- Ingested external benchmarks (OpenLLM, LMSYS, LiveBench, etc.)
CREATE TABLE IF NOT EXISTS external_benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    normalized_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    benchmark_date TEXT,
    fetched_at REAL NOT NULL,
    UNIQUE(source, external_id)
);
CREATE INDEX IF NOT EXISTS idx_external_benchmarks_norm_key ON external_benchmarks(normalized_key);
CREATE INDEX IF NOT EXISTS idx_external_benchmarks_source ON external_benchmarks(source);

-- Synthesized model capabilities and Pareto status
CREATE TABLE IF NOT EXISTS model_capabilities (
    model_key TEXT PRIMARY KEY,
    capabilities_json TEXT NOT NULL,
    suggested_role TEXT NOT NULL,
    routing_rationale TEXT NOT NULL,
    benchmark_confidence TEXT NOT NULL,
    benchmark_sources_json TEXT NOT NULL,
    pareto_status TEXT NOT NULL DEFAULT 'unranked',
    dominated_by TEXT,
    updated_at REAL NOT NULL
);

-- External feed ingestion rate quota tracking
CREATE TABLE IF NOT EXISTS external_feed_quota (
    source TEXT PRIMARY KEY,
    window_start REAL NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 0,
    last_attempt_at REAL,
    last_success_at REAL,
    last_status TEXT
);

-- Uploaded document persistence for .pdf, .txt, .md context injection & retrieval
CREATE TABLE IF NOT EXISTS uploaded_documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    extension TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 1,
    char_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    extracted_text TEXT NOT NULL,
    chunks_json TEXT NOT NULL,
    preview_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_uploaded_documents_expires ON uploaded_documents(expires_at);
CREATE INDEX IF NOT EXISTS idx_uploaded_documents_sha256 ON uploaded_documents(sha256);
"""


def estimate_cost_usd(model_prices: tuple[float, float], input_tokens: Optional[int], output_tokens: Optional[int]) -> Optional[float]:
    """USD cost calculation from token counts and price table (USD per 1M tokens)."""
    if input_tokens is None or output_tokens is None:
        return None
    in_price, out_price = model_prices
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000


class Tracker:
    def __init__(self, db_path: Path):
        self._db_path = db_path
        self._lock = threading.Lock()
        self._memory_conn: Optional[sqlite3.Connection] = None
        # In-memory dashboard cache (5s TTL) so frontend polling never table-scans.
        self._stats_cache: Optional[dict] = None
        self._stats_cache_at: float = 0.0
        self._stats_cache_ttl: float = 5.0
        # In-memory budget status cache (15s TTL) for sub-microsecond pre-request checks.
        self._budget_cache: Optional[dict] = None
        self._budget_cache_at: float = 0.0
        self._budget_cache_ttl: float = 15.0
        # In-memory feedback modifiers cache (15s TTL)
        self._feedback_cache: Optional[Dict[str, float]] = None
        self._feedback_cache_at: float = 0.0
        self._feedback_cache_ttl: float = 15.0
        # EWMA latency profile: model_id -> (ewma_latency_ms, sample_count).
        self._ewma: Dict[str, tuple] = {}
        self._ewma_alpha: float = 0.3

        # High-performance async background queue & recent buffer for zero-overhead writes
        self._write_queue: queue.Queue = queue.Queue()
        self._recent_buffer: "OrderedDict[int, dict]" = OrderedDict()
        self._recent_buffer_lock: threading.Lock = threading.Lock()
        self._id_lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()

        if str(db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM requests").fetchone()
            self._next_id: int = int(row[0]) if row else 0

        # Start background worker daemon
        self._worker_thread = threading.Thread(
            target=self._queue_worker, daemon=True, name="TrackerWriteWorker"
        )
        self._worker_thread.start()
        atexit.register(self.stop)

    def stop(self, timeout: float = 1.0) -> None:
        """Gracefully stop background worker thread."""
        self._stop_event.set()
        try:
            self._write_queue.put_nowait(None)
        except Exception:
            pass
        if hasattr(self, "_worker_thread") and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)

    def _queue_worker(self) -> None:
        while not self._stop_event.is_set():
            batch = []
            try:
                item = self._write_queue.get(timeout=0.5)
                if item is None:
                    break
                batch.append(item)
                while len(batch) < 50:
                    try:
                        nxt = self._write_queue.get_nowait()
                        if nxt is None:
                            break
                        batch.append(nxt)
                    except queue.Empty:
                        break
            except (queue.Empty, OSError):
                continue
            except Exception:
                break

            if batch:
                try:
                    self._persist_batch(batch)
                except Exception:
                    pass
                finally:
                    for _ in batch:
                        self._write_queue.task_done()

    def _persist_batch(self, batch: List[dict]) -> None:
        if not batch:
            return
        with self._lock, self._connect() as conn:
            insert_sql = """
                INSERT INTO requests (
                    id, timestamp, query, task_type, complexity, complexity_score,
                    answer_mode, analyzer_provider, analyzer_model, analyzer_latency_ms,
                    analyzer_input_tokens, analyzer_output_tokens, analyzer_cost,
                    target_tier, target_provider, selected_model, selected_provider,
                    routing_reason, context_relevant, input_tokens, output_tokens,
                    reasoning_tokens, total_tokens, latency_ms, total_latency_ms, ttft_ms,
                    estimated_cost, baseline_cost, savings_usd, savings_percent, success,
                    error, fallback_used, fallback_reason, escalation_used, escalation_reason,
                    original_tier, escalated_tier, required_capability,
                    strategy, candidates_json, selected_model_id, arm_epoch, feature_vector
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """
            rows = [item["row_tuple"] for item in batch]
            conn.executemany(insert_sql, rows)

            # Aggregate daily spend updates
            spend_by_day: Dict[str, List[float]] = {}
            for item in batch:
                day = item["day_key"]
                cost = item["spend"]
                if day not in spend_by_day:
                    spend_by_day[day] = [0.0, 0.0]
                spend_by_day[day][0] += 1.0
                spend_by_day[day][1] += cost

            for day, (req_count, spend_amt) in spend_by_day.items():
                conn.execute(
                    """
                    INSERT INTO daily_spend (day, requests, spend_usd)
                    VALUES (?, ?, ?)
                    ON CONFLICT(day) DO UPDATE SET
                        requests = requests + excluded.requests,
                        spend_usd = spend_usd + excluded.spend_usd
                    """,
                    (day, int(req_count), spend_amt),
                )

            # Update model_latency_profiles for any models in batch
            now_ts = time.time()
            for item in batch:
                m_id = item["selected_model"]
                if m_id and m_id in self._ewma:
                    conn.execute(
                        """
                        INSERT INTO model_latency_profiles (model_id, ewma_latency_ms, sample_count, last_updated)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(model_id) DO UPDATE SET
                            ewma_latency_ms = excluded.ewma_latency_ms,
                            sample_count = excluded.sample_count,
                            last_updated = excluded.last_updated
                        """,
                        (m_id, self._ewma[m_id][0], self._ewma[m_id][1], now_ts),
                    )
            conn.commit()
            self._invalidate_stats_cache()

    def flush_sync(self, timeout: float = 5.0) -> None:
        """Synchronously flushes all pending requests in the write queue to SQLite."""
        items = []
        while True:
            try:
                items.append(self._write_queue.get_nowait())
            except queue.Empty:
                break
        if items:
            try:
                self._persist_batch(items)
            except Exception:
                pass
            finally:
                for _ in items:
                    self._write_queue.task_done()

    def _connect(self) -> sqlite3.Connection:
        if str(self._db_path) == ":memory:":
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_conn.row_factory = sqlite3.Row
            return self._memory_conn
        conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA temp_store = MEMORY;")
            conn.execute("PRAGMA cache_size = -64000;")
            conn.execute("PRAGMA mmap_size = 268435456;")
        except Exception:
            pass
        return conn

    def _seed_starter_tiers(self, conn: sqlite3.Connection) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        starter_tiers = [
            (
                "tier_1", 1, "Tier 1: Minimal / Sub-second", None, "gemini",
                getattr(settings, "gemini_tier1_model", "gemini-3.5-flash-lite"),
                None, "auto", 1, 1, now_iso, now_iso
            ),
            (
                "tier_2", 2, "Tier 2: Fast Reasoning / OSS", None, "groq",
                getattr(settings, "groq_tier2_model", "openai/gpt-oss-20b"),
                None, "auto", 1, 1, now_iso, now_iso
            ),
            (
                "tier_3", 3, "Tier 3: Standard General / Balanced", None, "gemini",
                getattr(settings, "gemini_tier3_model", "gemini-3.6-flash"),
                None, "auto", 1, 1, now_iso, now_iso
            ),
            (
                "tier_4", 4, "Tier 4: Coding Specialist", None, "groq",
                getattr(settings, "groq_tier4_model", "qwen/qwen3.8-27b"),
                None, "auto", 1, 1, now_iso, now_iso
            ),
            (
                "tier_5", 5, "Tier 5: Deep Reasoning / OSS Heavy", None, "groq",
                getattr(settings, "groq_tier5_model", "openai/gpt-oss-120b"),
                None, "auto", 1, 1, now_iso, now_iso
            ),
            (
                "tier_6", 6, "Tier 6: Flagship / Multimodal Heavy", None, "gemini",
                getattr(settings, "gemini_tier6_model", "gemini-3.8-flash"),
                getattr(settings, "gemini_tier6_fallback_model", "gemini-3.5-flash"),
                "auto", 1, 1, now_iso, now_iso
            ),
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO tier_definitions (
                tier_id, tier_order, display_label, custom_alias, provider,
                endpoint_model, fallback_model, specialty_focus, arm_epoch,
                is_enabled, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            starter_tiers,
        )

    def _init_db(self):
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA)

            # Ensure all additive columns exist on requests table if migrated from older versions
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(requests)").fetchall()}
            required_cols = {
                "complexity_score": "REAL DEFAULT 0.5",
                "answer_mode": "TEXT DEFAULT 'switch'",
                "total_latency_ms": "REAL DEFAULT 0.0",
                "savings_usd": "REAL DEFAULT 0.0",
                "savings_percent": "REAL DEFAULT 0.0",
                "target_tier": "TEXT DEFAULT 'tier_1'",
                "target_provider": "TEXT DEFAULT 'gemini'",
                "selected_provider": "TEXT DEFAULT 'gemini'",
                "routing_reason": "TEXT",
                "fallback_reason": "TEXT",
                "escalation_used": "INTEGER DEFAULT 0",
                "escalation_reason": "TEXT",
                "original_tier": "TEXT",
                "escalated_tier": "TEXT",
                "required_capability": "TEXT",
                "analyzer_cost": "REAL DEFAULT 0.0",
                "analyzer_input_tokens": "INTEGER DEFAULT 0",
                "analyzer_output_tokens": "INTEGER DEFAULT 0",
                "analyzer_latency_ms": "REAL DEFAULT 0.0",
                "reasoning_tokens": "INTEGER DEFAULT 0",
                "total_tokens": "INTEGER DEFAULT 0",
                "candidates_json": "TEXT",
                "selected_model_id": "TEXT",
                "arm_epoch": "INTEGER DEFAULT 1",
                "feature_vector": "TEXT",
            }
            for col, col_def in required_cols.items():
                if col not in existing_cols:
                    try:
                        conn.execute(f"ALTER TABLE requests ADD COLUMN {col} {col_def}")
                    except Exception:
                        pass

            # Seed starter tiers if empty
            tier_check = conn.execute("SELECT COUNT(*) FROM tier_definitions").fetchone()
            if tier_check and tier_check[0] == 0:
                self._seed_starter_tiers(conn)

            # Populate in-memory EWMA from model_latency_profiles
            rows = conn.execute("SELECT model_id, ewma_latency_ms, sample_count FROM model_latency_profiles").fetchall()
            for r in rows:
                self._ewma[r["model_id"]] = (r["ewma_latency_ms"], r["sample_count"])
            conn.commit()

    def clean_dummy_data(self) -> None:
        """Purges old dummy records from database so only real transactions exist."""
        self.flush_sync()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM requests")
            conn.execute("DELETE FROM benchmarks")
            conn.execute("DELETE FROM daily_spend")
            conn.execute("DELETE FROM model_latency_profiles")
            conn.commit()
        with self._recent_buffer_lock:
            self._recent_buffer.clear()
        self._ewma.clear()
        self._invalidate_stats_cache()

    def record_request(
        self,
        *,
        query: str,
        task_type: str,
        complexity: str,
        complexity_score: float,
        analyzer_provider: str,
        analyzer_model: str,
        analyzer_latency_ms: float,
        analyzer_input_tokens: Optional[int],
        analyzer_output_tokens: Optional[int],
        analyzer_cost: Optional[float],
        target_tier: str,
        target_provider: str,
        selected_model: str,
        selected_provider: str,
        routing_reason: str,
        context_relevant: bool,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        total_tokens: Optional[int],
        latency_ms: float,
        total_latency_ms: float,
        ttft_ms: Optional[float],
        estimated_cost: Optional[float],
        baseline_cost: Optional[float],
        savings_usd: Optional[float],
        savings_percent: Optional[float],
        success: bool,
        error: Optional[str] = None,
        fallback_used: bool = False,
        fallback_reason: Optional[str] = None,
        escalation_used: bool = False,
        escalation_reason: Optional[str] = None,
        original_tier: Optional[str] = None,
        escalated_tier: Optional[str] = None,
        required_capability: Optional[str] = None,
        strategy: str = "balanced",
        candidates_json: Optional[str] = None,
        answer_mode: str = "switch",
        reasoning_tokens: Optional[int] = 0,
        analyzer_cost_usd: Optional[float] = None,
        total_cost_usd: Optional[float] = None,
        selected_model_id: Optional[str] = None,
        arm_epoch: int = 1,
        feature_vector: Optional[Union[str, List[float]]] = None,
    ) -> int:
        eff_analyzer_cost = analyzer_cost_usd if analyzer_cost_usd is not None else analyzer_cost
        eff_estimated_cost = estimated_cost

        # Calculate exact baseline savings
        if baseline_cost is not None and baseline_cost > 0:
            tot = ((eff_estimated_cost or 0.0) + (eff_analyzer_cost or 0.0))
            if savings_usd is None:
                savings_usd = max(0.0, baseline_cost - tot)
            if savings_percent is None:
                savings_percent = (savings_usd / baseline_cost * 100.0)

        measured_ms = total_latency_ms if total_latency_ms else latency_ms

        with self._id_lock:
            self._next_id += 1
            allocated_id = self._next_id

        # Update EWMA immediately in-memory under lock
        with self._lock:
            if success and selected_model and measured_ms:
                keys = [selected_model]
                if selected_provider:
                    keys.append(f"{selected_provider}:{selected_model}")
                for k in keys:
                    prev = self._ewma.get(k)
                    if prev and prev[1] > 0:
                        self._ewma[k] = (prev[0] + self._ewma_alpha * (measured_ms - prev[0]), prev[1] + 1)
                    else:
                        self._ewma[k] = (measured_ms, 1)

        now_ts = time.time()
        day_key = time.strftime("%Y-%m-%d", time.localtime(now_ts))
        spend_val = (eff_estimated_cost or 0.0) + (eff_analyzer_cost or 0.0)
        eff_selected_model_id = selected_model_id if selected_model_id is not None else selected_model
        if feature_vector is not None:
            eff_feature_vector = feature_vector if isinstance(feature_vector, str) else json.dumps(feature_vector)
        else:
            eff_feature_vector = None

        row_tuple = (
            allocated_id, now_ts, query, task_type, complexity, complexity_score,
            answer_mode, analyzer_provider, analyzer_model, analyzer_latency_ms,
            analyzer_input_tokens, analyzer_output_tokens, eff_analyzer_cost,
            target_tier, target_provider, selected_model, selected_provider,
            routing_reason, int(context_relevant), input_tokens, output_tokens,
            reasoning_tokens or 0, total_tokens, latency_ms, total_latency_ms, ttft_ms,
            eff_estimated_cost, baseline_cost, savings_usd, savings_percent, int(success),
            error, int(fallback_used), fallback_reason, int(escalation_used), escalation_reason,
            original_tier, escalated_tier, required_capability,
            strategy, candidates_json, eff_selected_model_id, arm_epoch, eff_feature_vector,
        )

        item = {
            "id": allocated_id,
            "row_tuple": row_tuple,
            "day_key": day_key,
            "spend": spend_val,
            "selected_model": selected_model,
        }

        with self._recent_buffer_lock:
            self._recent_buffer[allocated_id] = {
                "id": allocated_id,
                "timestamp": now_ts,
                "query": query,
                "task_type": task_type,
                "complexity": complexity,
                "complexity_score": complexity_score,
                "answer_mode": answer_mode,
                "analyzer_provider": analyzer_provider,
                "analyzer_model": analyzer_model,
                "analyzer_latency_ms": analyzer_latency_ms,
                "analyzer_input_tokens": analyzer_input_tokens,
                "analyzer_output_tokens": analyzer_output_tokens,
                "analyzer_cost": eff_analyzer_cost,
                "target_tier": target_tier,
                "target_provider": target_provider,
                "selected_model": selected_model,
                "selected_provider": selected_provider,
                "routing_reason": routing_reason,
                "context_relevant": int(context_relevant),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens or 0,
                "total_tokens": total_tokens,
                "latency_ms": latency_ms,
                "total_latency_ms": total_latency_ms,
                "ttft_ms": ttft_ms,
                "estimated_cost": eff_estimated_cost,
                "baseline_cost": baseline_cost,
                "savings_usd": savings_usd,
                "savings_percent": savings_percent,
                "success": int(success),
                "error": error,
                "fallback_used": int(fallback_used),
                "fallback_reason": fallback_reason,
                "escalation_used": int(escalation_used),
                "escalation_reason": escalation_reason,
                "original_tier": original_tier,
                "escalated_tier": escalated_tier,
                "required_capability": required_capability,
                "strategy": strategy,
                "candidates_json": candidates_json,
                "feedback": None,
                "selected_model_id": eff_selected_model_id,
                "arm_epoch": arm_epoch,
                "feature_vector": eff_feature_vector,
            }
            while len(self._recent_buffer) > 200:
                self._recent_buffer.popitem(last=False)

        self._write_queue.put(item)
        self._invalidate_stats_cache()
        return allocated_id

    def record_feedback(self, request_id: int, rating: int) -> bool:
        self.flush_sync()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE requests SET feedback=? WHERE id=?",
                (rating, request_id),
            )
            conn.commit()
        with self._recent_buffer_lock:
            if request_id in self._recent_buffer:
                self._recent_buffer[request_id]["feedback"] = rating
        self._feedback_cache = None
        self._invalidate_stats_cache()
        return cur.rowcount > 0

    def get_feedback_modifiers(self) -> Dict[str, float]:
        """Calculates dynamic reliability multipliers per model from user ratings (cached with 15s TTL)."""
        now = time.time()
        if self._feedback_cache is not None and (now - self._feedback_cache_at) < self._feedback_cache_ttl:
            return self._feedback_cache
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT selected_model, selected_model_id,
                           SUM(CASE WHEN feedback = 1 THEN 1 ELSE 0 END) as positive,
                           SUM(CASE WHEN feedback = -1 THEN 1 ELSE 0 END) as negative
                    FROM requests
                    WHERE feedback IS NOT NULL AND feedback != 0
                    GROUP BY selected_model, selected_model_id
                    """
                ).fetchall()
            modifiers = {}
            for r in rows:
                m_ep = r["selected_model"]
                m_id = r["selected_model_id"] if "selected_model_id" in r.keys() else None
                pos = r["positive"] or 0
                neg = r["negative"] or 0
                total = pos + neg
                if total >= 2:
                    ratio = (pos - neg) / total
                    mult = round(1.0 + 0.15 * ratio, 3)
                    if m_ep:
                        modifiers[m_ep] = mult
                    if m_id:
                        modifiers[m_id] = mult
            self._feedback_cache = modifiers
            self._feedback_cache_at = now
            return modifiers
        except Exception:
            return {}

    def record_model_latency(
        self,
        model_key: str,
        latency_ms: float,
        provider: Optional[str] = None,
        endpoint_model: Optional[str] = None,
    ) -> None:
        """Records an observed latency, indexing by canonical provider:model and model_key."""
        if latency_ms <= 0:
            return
        keys = set()
        if model_key:
            keys.add(model_key)
        if provider and endpoint_model:
            keys.add(f"{provider}:{endpoint_model}")
            keys.add(endpoint_model)
        elif ":" in model_key:
            parts = model_key.split(":", 1)
            keys.add(parts[1])

        now_ts = time.time()
        with self._lock:
            for k in keys:
                prev = self._ewma.get(k)
                if prev and prev[1] > 0:
                    self._ewma[k] = (prev[0] + self._ewma_alpha * (latency_ms - prev[0]), prev[1] + 1)
                else:
                    self._ewma[k] = (latency_ms, 1)

            with self._connect() as conn:
                for k in keys:
                    conn.execute(
                        """
                        INSERT INTO model_latency_profiles (model_id, ewma_latency_ms, sample_count, last_updated)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(model_id) DO UPDATE SET
                            ewma_latency_ms = excluded.ewma_latency_ms,
                            sample_count = excluded.sample_count,
                            last_updated = excluded.last_updated
                        """,
                        (k, self._ewma[k][0], self._ewma[k][1], now_ts),
                    )
                conn.commit()

    def get_latency_map(self) -> Dict[str, float]:
        """Returns map of EWMA latencies (ms) per model key."""
        with self._lock:
            return {model_id: round(v[0], 1) for model_id, v in self._ewma.items() if v[1] > 0}

    def get_latency_profile(self) -> Dict[str, float]:
        """EWMA of measured total latency (ms) per model, from real requests."""
        return self.get_latency_map()

    def _invalidate_stats_cache(self) -> None:
        self._stats_cache = None
        self._stats_cache_at = 0.0
        self._budget_cache = None
        self._budget_cache_at = 0.0

    def recent_requests(self, limit: int = 20) -> List[HistoryRow]:
        self.flush_sync()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM requests ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_history(r) for r in rows]

    def get_history(self, limit: int = 20) -> List[HistoryRow]:
        """Alias for recent_requests."""
        return self.recent_requests(limit=limit)

    def request_detail(self, request_id: int) -> Optional[dict]:
        with self._recent_buffer_lock:
            cached = self._recent_buffer.get(request_id)
        if cached:
            out = dict(cached)
            out["timestamp_fmt"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(cached["timestamp"]))
            out["routed_model"] = out.get("selected_model")
            tot_cost = (out.get("estimated_cost") or 0.0) + (out.get("analyzer_cost") or 0.0)
            out["total_cost_usd"] = tot_cost
            out["prompt_tokens"] = out.get("input_tokens") or 0
            out["completion_tokens"] = out.get("output_tokens") or 0
            if cached.get("candidates_json"):
                try:
                    out["candidates"] = json.loads(cached["candidates_json"])
                except Exception:
                    out["candidates"] = []
            else:
                out["candidates"] = []
            if cached.get("feature_vector"):
                try:
                    out["feature_vector"] = json.loads(cached["feature_vector"]) if isinstance(cached["feature_vector"], str) else cached["feature_vector"]
                except Exception:
                    out["feature_vector"] = None
            else:
                out["feature_vector"] = None
            return out

        self.flush_sync()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()
        if not row:
            return None
        out = dict(row)
        out["timestamp_fmt"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row["timestamp"]))
        out["routed_model"] = out.get("selected_model")
        tot_cost = (out.get("estimated_cost") or 0.0) + (out.get("analyzer_cost") or 0.0)
        out["total_cost_usd"] = tot_cost
        out["prompt_tokens"] = out.get("input_tokens") or 0
        out["completion_tokens"] = out.get("output_tokens") or 0
        if row["candidates_json"]:
            try:
                out["candidates"] = json.loads(row["candidates_json"])
            except Exception:
                out["candidates"] = []
        else:
            out["candidates"] = []
        fv = row["feature_vector"] if "feature_vector" in row.keys() else None
        if fv:
            try:
                out["feature_vector"] = json.loads(fv) if isinstance(fv, str) else fv
            except Exception:
                out["feature_vector"] = None
        else:
            out["feature_vector"] = None
        return out

    def get_request(self, request_id: int) -> Optional[dict]:
        """Alias for request_detail."""
        return self.request_detail(request_id)

    def budget_status(self) -> dict:
        now_mono = time.monotonic()
        if self._budget_cache is not None and (now_mono - self._budget_cache_at) < self._budget_cache_ttl:
            return self._budget_cache

        now = time.time()
        month_ago = time.strftime("%Y-%m-%d", time.localtime(now - (86400 * 30)))
        today = time.strftime("%Y-%m-%d", time.localtime(now))
        with self._lock, self._connect() as conn:
            day_row = conn.execute(
                "SELECT requests, spend_usd FROM daily_spend WHERE day = ?", (today,)
            ).fetchone()
            month_row = conn.execute(
                "SELECT COALESCE(SUM(requests), 0) AS n, COALESCE(SUM(spend_usd), 0) AS s FROM daily_spend WHERE day >= ?",
                (month_ago,),
            ).fetchone()
            rollup_has_data = month_row["n"] > 0
            if rollup_has_data:
                day_spend = day_row["spend_usd"] if day_row else 0.0
                month_spend = month_row["s"]
            else:
                day_start = now - (now % 86400)
                month_start = now - (now % (86400 * 30))
                day_spend = conn.execute(
                    "SELECT COALESCE(SUM(COALESCE(estimated_cost,0) + COALESCE(analyzer_cost,0)), 0) AS s FROM requests WHERE timestamp >= ? AND success=1",
                    (day_start,),
                ).fetchone()["s"]
                month_spend = conn.execute(
                    "SELECT COALESCE(SUM(COALESCE(estimated_cost,0) + COALESCE(analyzer_cost,0)), 0) AS s FROM requests WHERE timestamp >= ? AND success=1",
                    (month_start,),
                ).fetchone()["s"]
        res = {
            "day_spend": day_spend,
            "month_spend": month_spend,
            "daily_budget_usd": getattr(settings, "daily_budget_usd", 50.0),
            "monthly_budget_usd": getattr(settings, "monthly_budget_usd", 500.0),
        }
        self._budget_cache = res
        self._budget_cache_at = now_mono
        return res

    def record_benchmark(self, benchmark_data: dict) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO benchmarks (
                    timestamp, total_queries, baseline1_cost, baseline2_cost,
                    smart_cost, savings_percent, speedup_percent, benchmark_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    benchmark_data.get("total_queries", 0),
                    benchmark_data.get("baseline1_total_cost_usd", 0.0),
                    benchmark_data.get("baseline2_total_cost_usd", 0.0),
                    benchmark_data.get("smart_total_cost_usd", 0.0),
                    benchmark_data.get("overall_cost_savings_percent", 0.0),
                    benchmark_data.get("overall_speedup_percent", 0.0),
                    json.dumps(benchmark_data),
                ),
            )
            conn.commit()
            return cur.lastrowid

    def get_benchmarks(self, limit: int = 10) -> List[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM benchmarks ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["data"] = json.loads(r["benchmark_json"])
            except Exception:
                d["data"] = {}
            out.append(d)
        return out

    def _dashboard_stats_uncached(self) -> dict:
        self.flush_sync()
        with self._lock, self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(success) AS successes,
                    AVG(latency_ms) AS avg_gen_latency,
                    AVG(total_latency_ms) AS avg_total_latency,
                    SUM(estimated_cost) AS total_model_cost,
                    SUM(analyzer_cost) AS total_analyzer_cost,
                    SUM(baseline_cost) AS total_baseline_cost,
                    SUM(savings_usd) AS total_savings_usd,
                    SUM(total_tokens) AS total_tokens,
                    SUM(fallback_used) AS fallbacks,
                    SUM(escalation_used) AS escalations,
                    SUM(CASE WHEN feedback=1 THEN 1 ELSE 0 END) AS good,
                    SUM(CASE WHEN feedback=-1 THEN 1 ELSE 0 END) AS poor,
                    SUM(CASE WHEN answer_mode='self' THEN 1 ELSE 0 END) AS self_count,
                    SUM(CASE WHEN answer_mode='switch' THEN 1 ELSE 0 END) AS switch_count,
                    SUM(CASE WHEN context_relevant=1 THEN 1 ELSE 0 END) AS context_count
                FROM requests
                """
            ).fetchone()

            model_dist = conn.execute(
                "SELECT selected_model AS name, COUNT(*) AS count, selected_provider AS provider FROM requests GROUP BY selected_model ORDER BY count DESC"
            ).fetchall()

            analyzer_dist = conn.execute(
                "SELECT analyzer_model AS name, COUNT(*) AS count FROM requests GROUP BY analyzer_model ORDER BY count DESC"
            ).fetchall()

            decision_dist = conn.execute(
                "SELECT answer_mode AS name, COUNT(*) AS count FROM requests GROUP BY answer_mode ORDER BY count DESC"
            ).fetchall()

            provider_dist = conn.execute(
                "SELECT selected_provider AS name, COUNT(*) AS count FROM requests GROUP BY selected_provider ORDER BY count DESC"
            ).fetchall()

            tier_dist = conn.execute(
                "SELECT target_tier AS name, COUNT(*) AS count FROM requests GROUP BY target_tier ORDER BY count DESC"
            ).fetchall()

            task_dist = conn.execute(
                "SELECT task_type AS name, COUNT(*) AS count FROM requests GROUP BY task_type ORDER BY count DESC"
            ).fetchall()

            complexity_dist = conn.execute(
                "SELECT complexity AS name, COUNT(*) AS count FROM requests GROUP BY complexity ORDER BY count DESC"
            ).fetchall()

            model_perf = conn.execute(
                """
                SELECT
                    selected_model AS model,
                    selected_provider AS provider,
                    COUNT(*) AS count,
                    AVG(latency_ms) AS avg_latency_ms,
                    AVG(total_latency_ms) AS avg_total_latency_ms,
                    SUM(estimated_cost) AS total_cost_usd,
                    SUM(total_tokens) AS total_tokens,
                    AVG(success) AS success_rate
                FROM requests
                GROUP BY selected_model, selected_provider
                ORDER BY count DESC
                """
            ).fetchall()

            recent = conn.execute("SELECT * FROM requests ORDER BY timestamp DESC LIMIT 20").fetchall()

        total = totals["total"] or 0
        successes = totals["successes"] or 0
        total_cost = (totals["total_model_cost"] or 0.0) + (totals["total_analyzer_cost"] or 0.0)
        baseline_cost = totals["total_baseline_cost"] or 0.0
        savings_usd = max(0.0, baseline_cost - total_cost)
        savings_percent = (savings_usd / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

        self_count = totals["self_count"] or 0
        switch_count = totals["switch_count"] or 0
        switch_rate = (switch_count / total) if total else 0.0
        context_count = totals["context_count"] or 0

        distributions = {
            "complexity_distribution": [dict(r) for r in complexity_dist],
            "task_distribution": [dict(r) for r in task_dist],
            "tier_distribution": [dict(r) for r in tier_dist],
            "provider_distribution": [dict(r) for r in provider_dist],
            "model_distribution": [dict(r) for r in model_dist],
            "analyzer_distribution": [dict(r) for r in analyzer_dist],
            "decision_distribution": [dict(r) for r in decision_dist],
        }

        return {
            "total_requests": total,
            "successful_requests": successes,
            "failed_requests": total - successes,
            "success_rate": (successes / total) if total else 0.0,
            "average_latency_ms": round(totals["avg_gen_latency"] or 0.0, 1),
            "average_total_latency_ms": round(totals["avg_total_latency"] or 0.0, 1),
            "total_cost_usd": round(total_cost, 6),
            "baseline_cost_usd": round(baseline_cost, 6),
            "estimated_savings_usd": round(savings_usd, 6),
            "savings_usd": round(savings_usd, 6),
            "savings_percent": round(savings_percent, 1),
            "total_tokens": totals["total_tokens"] or 0,
            "fallback_count": totals["fallbacks"] or 0,
            "fallbacks": totals["fallbacks"] or 0,
            "escalation_count": totals["escalations"] or 0,
            "feedback_good": totals["good"] or 0,
            "feedback_poor": totals["poor"] or 0,
            "self_answered": self_count,
            "switched": switch_count,
            "switch_rate": round(switch_rate, 3),
            "context_used": context_count,
            "model_distribution": [dict(r) for r in model_dist],
            "analyzer_distribution": [dict(r) for r in analyzer_dist],
            "decision_distribution": [dict(r) for r in decision_dist],
            "tier_distribution": [dict(r) for r in tier_dist],
            "task_distribution": [dict(r) for r in task_dist],
            "complexity_distribution": [dict(r) for r in complexity_dist],
            "distributions": distributions,
            "model_performance": [dict(r) for r in model_perf],
            "recent_requests": [_row_to_history(r) for r in recent],
            "budget": self.budget_status(),
        }

    def dashboard_stats(self) -> dict:
        now = time.monotonic()
        if self._stats_cache is not None and (now - self._stats_cache_at) < self._stats_cache_ttl:
            return self._stats_cache
        result = self._dashboard_stats_uncached()
        self._stats_cache = result
        self._stats_cache_at = now
        return result

    def get_stats(self) -> dict:
        """Alias for dashboard_stats."""
        return self.dashboard_stats()


def _row_to_history(r) -> HistoryRow:
    tot_cost = (r["estimated_cost"] or 0.0) + (r["analyzer_cost"] or 0.0) if (r["estimated_cost"] is not None or r["analyzer_cost"] is not None) else None
    tot_lat = r["total_latency_ms"] if "total_latency_ms" in r.keys() and r["total_latency_ms"] else r["latency_ms"]
    ans_mode = r["answer_mode"] if "answer_mode" in r.keys() and r["answer_mode"] else "switch"
    reasoning_toks = r["reasoning_tokens"] if "reasoning_tokens" in r.keys() else 0
    escalation_used = bool(r["escalation_used"]) if "escalation_used" in r.keys() else False
    original_tier = r["original_tier"] if "original_tier" in r.keys() else None
    escalated_tier = r["escalated_tier"] if "escalated_tier" in r.keys() else None
    escalation_reason = r["escalation_reason"] if "escalation_reason" in r.keys() else None
    required_capability = r["required_capability"] if "required_capability" in r.keys() else None

    return HistoryRow(
        id=r["id"],
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["timestamp"])),
        query=r["query"],
        task_type=r["task_type"],
        complexity=r["complexity"],
        selected_model=r["selected_model"],
        provider=r["selected_provider"] if "selected_provider" in r.keys() else "gemini",
        answer_mode=ans_mode,
        fallback_used=bool(r["fallback_used"]),
        escalation_used=escalation_used,
        escalated=escalation_used,
        original_tier=original_tier,
        escalated_tier=escalated_tier,
        escalation_reason=escalation_reason,
        required_capability=required_capability,
        input_tokens=r["input_tokens"],
        output_tokens=r["output_tokens"],
        reasoning_tokens=reasoning_toks,
        total_tokens=r["total_tokens"] if "total_tokens" in r.keys() else None,
        estimated_cost_usd=r["estimated_cost"],
        total_cost_usd=tot_cost,
        latency_ms=round(r["latency_ms"], 1) if r["latency_ms"] is not None else 0.0,
        total_latency_ms=round(tot_lat, 1) if tot_lat is not None else 0.0,
        success=bool(r["success"]),
        feedback=r["feedback"],
        routing_reason=r["routing_reason"] if "routing_reason" in r.keys() else None,
        analyzer_model=r["analyzer_model"] if "analyzer_model" in r.keys() else None,
    )


tracker = Tracker(settings.database_path)
