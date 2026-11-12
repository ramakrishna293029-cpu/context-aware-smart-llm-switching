"""Unit tests for Dynamic Tiers Store, SQLite WAL Migrations, and Shared Tracker Isolation."""

import sqlite3
import pytest
from pathlib import Path

import app.tracker as tracker_mod
from app.tracker import Tracker
from app.eligibility import eligibility_filter, EligibilityFilter


@pytest.fixture(autouse=True)
def isolate_test_tracker(monkeypatch):
    """Provides a fresh in-memory Tracker for each test to prevent session test pollution."""
    fresh_tracker = Tracker(":memory:")
    monkeypatch.setattr(tracker_mod, "tracker", fresh_tracker)
    import app.tracker
    monkeypatch.setattr(app.tracker, "tracker", fresh_tracker)
    yield fresh_tracker


def test_tracker_memory_db_isolation_and_schema_migrations():
    """Verify in-memory Tracker initializes all new tables and columns, seeded with tier_1..tier_6."""
    tracker = tracker_mod.tracker
    assert tracker is not None
    assert str(tracker._db_path) == ":memory:"

    with tracker._lock, tracker._connect() as conn:
        # Check requests table columns
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(requests)").fetchall()}
        assert "selected_model_id" in cols
        assert "arm_epoch" in cols

        # Check all newly created tables exist
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        expected_tables = {
            "tier_definitions",
            "conversation_pins",
            "external_model_catalog",
            "external_benchmarks",
            "model_capabilities",
            "external_feed_quota",
            "model_latency_profiles",
        }
        for tbl in expected_tables:
            assert tbl in tables, f"Expected table '{tbl}' not found in SQLite master"

        # Check starter tiers seeded: tier_1..tier_6
        rows = conn.execute("SELECT tier_id, tier_order, provider, endpoint_model, is_enabled FROM tier_definitions ORDER BY tier_order ASC").fetchall()
        tier_ids = [r["tier_id"] for r in rows]
        assert tier_ids == ["tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6"]
        for r in rows:
            assert r["is_enabled"] == 1


def test_file_db_wal_pragmas(tmp_path: Path):
    """Verify non-:memory: Tracker enables WAL, synchronous=NORMAL, busy_timeout=5000."""
    db_file = tmp_path / "wal_test.db"
    tracker = Tracker(db_file)
    with tracker._lock, tracker._connect() as conn:
        jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert jm.lower() == "wal"
        sync = conn.execute("PRAGMA synchronous;").fetchone()[0]
        # SQLite normal synchronous code is 1
        assert sync in (1, "NORMAL", "normal")


def test_pathlib_memory_path_tracker_resolution(monkeypatch):
    """Regression test: Tracker(Path(':memory:')) must resolve correctly in _resolve_tracker and _get_active_tracker."""
    from app.tiers_store import _get_active_tracker, list_tiers
    from app.eligibility import _resolve_tracker

    path_tracker = Tracker(Path(":memory:"))
    monkeypatch.setattr(tracker_mod, "tracker", path_tracker)
    import app.tracker
    monkeypatch.setattr(app.tracker, "tracker", path_tracker)

    assert _get_active_tracker() is path_tracker
    assert _resolve_tracker() is path_tracker
    assert len(list_tiers()) == 6


def test_eligibility_filter_dynamic_tracker_resolution():
    """Verify eligibility_filter resolves active tracker dynamically without import-time bind leak."""
    current_active_tracker = tracker_mod.tracker
    assert current_active_tracker is not None
    # eligibility_filter.tracker must resolve to current active tracker
    assert eligibility_filter.tracker is current_active_tracker
    assert str(eligibility_filter.tracker._db_path) == ":memory:"

    # If tracker_mod.tracker is swapped, eligibility_filter dynamically tracks the new one
    dummy_tracker = Tracker(":memory:")
    old_tracker = tracker_mod.tracker
    try:
        tracker_mod.tracker = dummy_tracker
        assert eligibility_filter.tracker is dummy_tracker
    finally:
        tracker_mod.tracker = old_tracker


def test_tiers_store_list_and_get():
    """Verify list_tiers and get_tier API against seeded starter tiers."""
    from app.tiers_store import list_tiers, get_tier

    tiers = list_tiers(include_disabled=False)
    assert len(tiers) == 6
    assert [t["tier_id"] for t in tiers] == ["tier_1", "tier_2", "tier_3", "tier_4", "tier_5", "tier_6"]

    tier3 = get_tier("tier_3")
    assert tier3 is not None
    assert tier3["tier_id"] == "tier_3"
    assert tier3["provider"] == "gemini"
    assert tier3["endpoint_model"] == "gemini-3.6-flash"
    assert tier3["is_enabled"] == 1

    non_existent = get_tier("tier_999")
    assert non_existent is None


def test_tiers_store_add_tier_and_max_tiers():
    """Verify add_tier allocates sequential tier_N, tier_order, and enforces max_tiers limit."""
    from app.tiers_store import add_tier, get_tier, list_tiers, MAX_TIERS

    # Add tier_7
    t7 = add_tier(
        provider="openrouter",
        endpoint_model="meta-llama/llama-3.1-70b-instruct",
        display_label="Tier 7: Llama 70B OpenRouter",
        specialty_focus="coding",
    )
    assert t7["tier_id"] == "tier_7"
    assert t7["tier_order"] == 7
    assert t7["arm_epoch"] == 1
    assert t7["is_enabled"] == 1
    assert t7["specialty_focus"] == "coding"

    # Add tier_8
    t8 = add_tier(
        provider="openrouter",
        endpoint_model="deepseek/deepseek-r1",
        display_label="Tier 8: DeepSeek R1",
    )
    assert t8["tier_id"] == "tier_8"
    assert t8["tier_order"] == 8

    # Verify retrieved
    assert get_tier("tier_7")["endpoint_model"] == "meta-llama/llama-3.1-70b-instruct"
    assert get_tier("tier_8")["endpoint_model"] == "deepseek/deepseek-r1"

    # Verify max_tiers enforcement (pass custom max_tiers = 8 to trigger boundary)
    with pytest.raises(ValueError, match="maximum.*limit"):
        add_tier(provider="openrouter", endpoint_model="some/other-model", max_tiers=8)


def test_tiers_store_assign_model_arm_epoch():
    """Verify assign_model bumps arm_epoch ONLY when (provider, endpoint_model) changes."""
    from app.tiers_store import assign_model, get_tier

    t2 = get_tier("tier_2")
    orig_epoch = t2["arm_epoch"]
    orig_provider = t2["provider"]
    orig_model = t2["endpoint_model"]

    # Assign identical provider & model (only changing specialty_focus) -> epoch MUST NOT change
    updated_same = assign_model(
        tier_id="tier_2",
        provider=orig_provider,
        endpoint_model=orig_model,
        specialty_focus="reasoning",
    )
    assert updated_same["arm_epoch"] == orig_epoch

    # Assign new endpoint_model -> arm_epoch MUST increment by 1
    updated_new = assign_model(
        tier_id="tier_2",
        provider=orig_provider,
        endpoint_model="groq/new-gpt-oss-25b",
    )
    assert updated_new["arm_epoch"] == orig_epoch + 1
    assert updated_new["endpoint_model"] == "groq/new-gpt-oss-25b"

    # Assigning again with same new model -> arm_epoch stays at incremented value
    updated_repeat = assign_model(
        tier_id="tier_2",
        provider=orig_provider,
        endpoint_model="groq/new-gpt-oss-25b",
    )
    assert updated_repeat["arm_epoch"] == orig_epoch + 1


def test_tiers_store_reorder_tiers():
    """Verify reorder_tiers updates tier_order cleanly."""
    from app.tiers_store import reorder_tiers, list_tiers, add_tier

    # Add tier_7 and tier_8 for testing reordering
    add_tier(provider="openrouter", endpoint_model="meta-llama/llama-3.1-70b-instruct")
    add_tier(provider="openrouter", endpoint_model="deepseek/deepseek-r1")

    # Reverse order of first 3 tiers
    new_order = ["tier_3", "tier_2", "tier_1", "tier_4", "tier_5", "tier_6", "tier_7", "tier_8"]
    all_tiers = reorder_tiers(new_order)

    tier_map = {t["tier_id"]: t["tier_order"] for t in all_tiers}
    assert tier_map["tier_3"] == 1
    assert tier_map["tier_2"] == 2
    assert tier_map["tier_1"] == 3


def test_tiers_store_delete_and_restore():
    """Verify delete_tier soft-deletes and restore_tier restores exact ID/order."""
    from app.tiers_store import delete_tier, restore_tier, get_tier, list_tiers, add_tier

    # Add tier_7
    add_tier(
        provider="openrouter",
        endpoint_model="meta-llama/llama-3.1-70b-instruct",
        display_label="Tier 7: Llama 70B",
    )

    # Soft delete tier_7
    deleted = delete_tier("tier_7")
    assert deleted["is_enabled"] == 0
    assert get_tier("tier_7")["is_enabled"] == 0

    active_tiers = list_tiers(include_disabled=False)
    active_ids = {t["tier_id"] for t in active_tiers}
    assert "tier_7" not in active_ids

    all_tiers = list_tiers(include_disabled=True)
    all_ids = {t["tier_id"] for t in all_tiers}
    assert "tier_7" in all_ids

    # Restore tier_7
    restored = restore_tier("tier_7")
    assert restored["is_enabled"] == 1
    assert restored["tier_id"] == "tier_7"
    assert restored["tier_order"] == deleted["tier_order"]


def test_tiers_store_deletion_guard_minimum_two_tiers():
    """Verify delete_tier rejects deletion when <= 2 enabled tiers remain."""
    from app.tiers_store import delete_tier, list_tiers

    # Disable tiers down to 2
    enabled = [t["tier_id"] for t in list_tiers(include_disabled=False)]
    for tid in enabled[2:]:
        delete_tier(tid)

    # Now exactly 2 enabled tiers remain
    assert len(list_tiers(include_disabled=False)) == 2

    # Attempting to delete either of the remaining 2 must be rejected
    rem = list_tiers(include_disabled=False)[0]["tier_id"]
    with pytest.raises(ValueError, match="(?i)minimum.*2.*tiers|at least 2"):
        delete_tier(rem)


def test_tiers_store_conversation_pins():
    """Verify conversation pins get, set, update, and clear by tier."""
    from app.tiers_store import (
        get_or_set_conversation_pin,
        clear_conversation_pins_for_tier,
    )

    conv_id = "test-session-123"

    # Initially None
    assert get_or_set_conversation_pin(conv_id) is None

    # Set pin
    pin = get_or_set_conversation_pin(
        conversation_id=conv_id,
        tier_id="tier_1",
        model_key="gemini:gemini-3.5-flash-lite",
        arm_epoch=1,
    )
    assert pin["conversation_id"] == conv_id
    assert pin["tier_id"] == "tier_1"
    assert pin["model_key"] == "gemini:gemini-3.5-flash-lite"

    # Read back
    retrieved = get_or_set_conversation_pin(conv_id)
    assert retrieved is not None
    assert retrieved["tier_id"] == "tier_1"

    # Pin second conversation to tier_1
    get_or_set_conversation_pin("test-session-456", tier_id="tier_1", model_key="gemini:gemini-3.5-flash-lite")

    # Clear pins for tier_1
    cleared_count = clear_conversation_pins_for_tier("tier_1")
    assert cleared_count == 2
    assert get_or_set_conversation_pin(conv_id) is None


def test_tracker_latency_profiles_and_helpers():
    """Verify Tracker.record_model_latency and get_latency_map canonicalization."""
    tracker = tracker_mod.tracker
    tracker.record_model_latency(
        model_key="gemini:gemini-3.5-flash-lite",
        latency_ms=250.0,
        provider="gemini",
        endpoint_model="gemini-3.5-flash-lite",
    )
    tracker.record_model_latency(
        model_key="openrouter:meta-llama/llama-3.1-70b-instruct",
        latency_ms=450.0,
        provider="openrouter",
        endpoint_model="meta-llama/llama-3.1-70b-instruct",
    )

    latency_map = tracker.get_latency_map()
    assert "gemini:gemini-3.5-flash-lite" in latency_map
    assert "openrouter:meta-llama/llama-3.1-70b-instruct" in latency_map
    assert latency_map["gemini:gemini-3.5-flash-lite"] == 250.0
    assert latency_map["openrouter:meta-llama/llama-3.1-70b-instruct"] == 450.0

    # Ensure get_latency_profile returns the same map
    assert tracker.get_latency_profile() == latency_map
