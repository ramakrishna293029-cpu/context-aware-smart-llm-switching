"""Dynamic Tiers Store: Thread-safe persistence and configuration for LLM tiers.

Manages dynamic routing tiers, manual model assignments, tier reordering,
soft-deletion/restoration, and sticky conversation pins.
All operations execute against the shared, active SQLite Tracker connection.
"""

from datetime import datetime, timezone
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import model_matcher
from . import tracker as tracker_mod

MAX_TIERS = 24


class DuplicateTierModelError(ValueError):
    """Raised when an active tier attempts to reuse a model already assigned to another tier."""

    def __init__(self, message: str, conflict_tier_id: Optional[str] = None):
        super().__init__(message)
        self.conflict_tier_id = conflict_tier_id


def _canonical_tier_model_key(provider: str, endpoint_model: str) -> str:
    """Computes canonical comparison identity so aliased prefixes don't silently duplicate a model."""
    p = (provider or "").strip().lower()
    m = (endpoint_model or "").strip().lower()
    norm = model_matcher.normalize_model_id(endpoint_model)
    if norm:
        return f"norm:{norm}"
    return f"{p}:{m}"


def _find_conflicting_tier(
    conn: Any,
    provider: str,
    endpoint_model: str,
    exclude_tier_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    target_key = _canonical_tier_model_key(provider, endpoint_model)
    exact_pair = ((provider or "").strip().lower(), (endpoint_model or "").strip().lower())
    rows = conn.execute(
        "SELECT * FROM tier_definitions WHERE is_enabled = 1 ORDER BY tier_order ASC"
    ).fetchall()
    for r in rows:
        rd = dict(r)
        if exclude_tier_id and rd["tier_id"] == exclude_tier_id:
            continue
        row_pair = ((rd.get("provider") or "").strip().lower(), (rd.get("endpoint_model") or "").strip().lower())
        if row_pair == exact_pair or _canonical_tier_model_key(*row_pair) == target_key:
            return rd
    return None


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


def _row_to_dict(row: Any) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return dict(row)


def _extract_tier_num(tier_id: str) -> int:
    m = re.match(r"^tier_(\d+)$", str(tier_id))
    return int(m.group(1)) if m else 9999


def normalize_tier_orders() -> None:
    """Ensures tiers with unassigned (null/0) tier_order get a valid sequential order."""
    try:
        tracker = _get_active_tracker()
        with tracker._lock, tracker._connect() as conn:
            rows = conn.execute("SELECT tier_id, tier_order FROM tier_definitions").fetchall()
            valid_orders = [r["tier_order"] for r in rows if r["tier_order"] is not None and r["tier_order"] > 0]
            if len(valid_orders) == len(rows) and len(set(valid_orders)) == len(rows):
                return

            sorted_rows = sorted(
                rows,
                key=lambda r: (
                    r["tier_order"] if (r["tier_order"] is not None and r["tier_order"] > 0) else 9999,
                    _extract_tier_num(r["tier_id"]),
                ),
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            for idx, r in enumerate(sorted_rows, start=1):
                conn.execute(
                    "UPDATE tier_definitions SET tier_order = ?, updated_at = ? WHERE tier_id = ?",
                    (idx, now_iso, r["tier_id"]),
                )
            conn.commit()
    except Exception:
        pass


def list_tiers(include_disabled: bool = False) -> List[Dict[str, Any]]:
    """Lists all configured tiers ordered by tier_order ASC, tier_id ASC."""
    normalize_tier_orders()
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        if include_disabled:
            query = "SELECT * FROM tier_definitions ORDER BY tier_order ASC, tier_id ASC"
            rows = conn.execute(query).fetchall()
        else:
            query = "SELECT * FROM tier_definitions WHERE is_enabled = 1 ORDER BY tier_order ASC, tier_id ASC"
            rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]


def get_tier(tier_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a single tier by tier_id, or None if not found."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        row = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (tier_id,)
        ).fetchone()
        return _row_to_dict(row)


def add_tier(
    provider: str,
    endpoint_model: str,
    display_label: Optional[str] = None,
    specialty_focus: str = "auto",
    fallback_model: Optional[str] = None,
    custom_alias: Optional[str] = None,
    max_tiers: int = MAX_TIERS,
) -> Dict[str, Any]:
    """Adds a new sequential tier (e.g. tier_7, tier_8) enforcing max_tiers safety limit."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        # Enforce strict multi-model uniqueness across all active tiers
        conflict = _find_conflicting_tier(conn, provider, endpoint_model)
        if conflict is not None:
            raise DuplicateTierModelError(
                f"Model '{provider}:{endpoint_model}' is already assigned to active tier '{conflict['tier_id']}'. "
                "Each tier must use a distinct model.",
                conflict_tier_id=conflict["tier_id"],
            )

        # Check current count of tiers
        count_row = conn.execute("SELECT COUNT(*) FROM tier_definitions").fetchone()
        current_count = int(count_row[0]) if count_row else 0
        if current_count >= max_tiers:
            raise ValueError(
                f"Cannot add tier: maximum tier limit of {max_tiers} reached (currently {current_count})"
            )

        # Allocate next sequential tier_N ID
        rows = conn.execute("SELECT tier_id FROM tier_definitions").fetchall()
        max_n = 0
        for r in rows:
            m = re.match(r"^tier_(\d+)$", r["tier_id"])
            if m:
                n = int(m.group(1))
                if n > max_n:
                    max_n = n

        next_n = max(6, max_n) + 1
        new_tier_id = f"tier_{next_n}"

        # Allocate next tier_order
        order_row = conn.execute("SELECT COALESCE(MAX(tier_order), 0) FROM tier_definitions").fetchone()
        next_order = (int(order_row[0]) if order_row else 0) + 1

        label = display_label or f"Tier {next_n}: {endpoint_model}"
        now_iso = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO tier_definitions (
                tier_id, tier_order, display_label, custom_alias, provider,
                endpoint_model, fallback_model, specialty_focus, arm_epoch,
                is_enabled, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)
            """,
            (
                new_tier_id,
                next_order,
                label,
                custom_alias,
                provider,
                endpoint_model,
                fallback_model,
                specialty_focus,
                now_iso,
                now_iso,
            ),
        )
        conn.commit()

        row = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (new_tier_id,)
        ).fetchone()
        return dict(row)


def assign_model(
    tier_id: str,
    provider: str,
    endpoint_model: str,
    fallback_model: Optional[str] = None,
    specialty_focus: Optional[str] = None,
    allow_swap: bool = False,
) -> Dict[str, Any]:
    """Updates a tier's model assignment, enforcing multi-model uniqueness unless allow_swap=True."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        existing = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (tier_id,)
        ).fetchone()
        if not existing:
            raise KeyError(f"Tier '{tier_id}' not found")

        curr_provider = existing["provider"]
        curr_model = existing["endpoint_model"]
        curr_epoch = existing["arm_epoch"]
        eff_fallback = fallback_model if fallback_model is not None else existing["fallback_model"]
        eff_focus = specialty_focus if specialty_focus is not None else existing["specialty_focus"]
        now_iso = datetime.now(timezone.utc).isoformat()

        conflict = _find_conflicting_tier(conn, provider, endpoint_model, exclude_tier_id=tier_id)
        if conflict is not None:
            if not allow_swap:
                raise DuplicateTierModelError(
                    f"Model '{provider}:{endpoint_model}' is already active on '{conflict['tier_id']}'. "
                    "Pass allow_swap=true to swap models between tiers cleanly.",
                    conflict_tier_id=conflict["tier_id"],
                )
            # Atomic swap between tier_id and conflicting tier
            conflict_id = conflict["tier_id"]
            conflict_epoch = int(conflict.get("arm_epoch") or 1) + 1
            conn.execute(
                """
                UPDATE tier_definitions
                SET provider = ?, endpoint_model = ?, fallback_model = ?,
                    specialty_focus = ?, arm_epoch = ?, updated_at = ?
                WHERE tier_id = ?
                """,
                (
                    curr_provider,
                    curr_model,
                    existing["fallback_model"],
                    existing["specialty_focus"],
                    conflict_epoch,
                    now_iso,
                    conflict_id,
                ),
            )

        # Increment arm_epoch only if the model identity actually changed
        if (curr_provider, curr_model) != (provider, endpoint_model):
            new_epoch = curr_epoch + 1
        else:
            new_epoch = curr_epoch

        conn.execute(
            """
            UPDATE tier_definitions
            SET provider = ?, endpoint_model = ?, fallback_model = ?,
                specialty_focus = ?, arm_epoch = ?, updated_at = ?
            WHERE tier_id = ?
            """,
            (
                provider,
                endpoint_model,
                eff_fallback,
                eff_focus,
                new_epoch,
                now_iso,
                tier_id,
            ),
        )
        conn.commit()

        updated = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (tier_id,)
        ).fetchone()
        return dict(updated)


def reorder_tiers(ordered_tier_ids: List[str]) -> List[Dict[str, Any]]:
    """Updates the display and execution sequence order of all given tiers."""
    tracker = _get_active_tracker()
    now_iso = datetime.now(timezone.utc).isoformat()
    with tracker._lock, tracker._connect() as conn:
        for order, tid in enumerate(ordered_tier_ids, start=1):
            conn.execute(
                "UPDATE tier_definitions SET tier_order = ?, updated_at = ? WHERE tier_id = ?",
                (order, now_iso, tid),
            )
        conn.commit()
    return list_tiers(include_disabled=False)


def delete_tier(tier_id: str) -> Dict[str, Any]:
    """Soft-disables a tier. Rejects deletion if <= 2 enabled tiers remain."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        existing = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (tier_id,)
        ).fetchone()
        if not existing:
            raise KeyError(f"Tier '{tier_id}' not found")

        if existing["is_enabled"] == 1:
            count_row = conn.execute(
                "SELECT COUNT(*) FROM tier_definitions WHERE is_enabled = 1"
            ).fetchone()
            enabled_count = int(count_row[0]) if count_row else 0
            if enabled_count <= 2:
                raise ValueError(
                    f"Cannot delete tier '{tier_id}': minimum of 2 enabled tiers required (currently {enabled_count})"
                )

            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "UPDATE tier_definitions SET is_enabled = 0, updated_at = ? WHERE tier_id = ?",
                (now_iso, tier_id),
            )
            conn.commit()

        updated = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (tier_id,)
        ).fetchone()
        return dict(updated)


def restore_tier(tier_id: str) -> Dict[str, Any]:
    """Restores a soft-disabled tier to is_enabled = 1 with its original ID and order."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        existing = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (tier_id,)
        ).fetchone()
        if not existing:
            raise KeyError(f"Tier '{tier_id}' not found")

        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE tier_definitions SET is_enabled = 1, updated_at = ? WHERE tier_id = ?",
            (now_iso, tier_id),
        )
        conn.commit()

        updated = conn.execute(
            "SELECT * FROM tier_definitions WHERE tier_id = ?", (tier_id,)
        ).fetchone()
        return dict(updated)


def get_or_set_conversation_pin(
    conversation_id: str,
    tier_id: Optional[str] = None,
    model_key: Optional[str] = None,
    arm_epoch: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Gets or sets sticky session pin for a conversation."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        if tier_id is None:
            row = conn.execute(
                "SELECT * FROM conversation_pins WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return _row_to_dict(row)

        now_iso = datetime.now(timezone.utc).isoformat()
        eff_model_key = model_key
        eff_arm_epoch = arm_epoch if arm_epoch is not None else 1

        if eff_model_key is None:
            t = conn.execute(
                "SELECT provider, endpoint_model, arm_epoch FROM tier_definitions WHERE tier_id = ?",
                (tier_id,),
            ).fetchone()
            if t:
                eff_model_key = f"{t['provider']}:{t['endpoint_model']}"
                if arm_epoch is None:
                    eff_arm_epoch = int(t["arm_epoch"])
            else:
                eff_model_key = ""

        conn.execute(
            """
            INSERT INTO conversation_pins (conversation_id, tier_id, model_key, arm_epoch, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                tier_id = excluded.tier_id,
                model_key = excluded.model_key,
                arm_epoch = excluded.arm_epoch,
                updated_at = excluded.updated_at
            """,
            (conversation_id, tier_id, eff_model_key, eff_arm_epoch, now_iso),
        )
        conn.commit()

        row = conn.execute(
            "SELECT * FROM conversation_pins WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        return dict(row)


def clear_conversation_pins_for_tier(tier_id: str) -> int:
    """Clears all conversation sticky pins associated with the specified tier."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        cursor = conn.execute(
            "DELETE FROM conversation_pins WHERE tier_id = ?", (tier_id,)
        )
        conn.commit()
        return cursor.rowcount


def clear_all_conversation_pins() -> int:
    """Clears all conversation sticky pins."""
    tracker = _get_active_tracker()
    with tracker._lock, tracker._connect() as conn:
        cursor = conn.execute("DELETE FROM conversation_pins")
        conn.commit()
        return cursor.rowcount
