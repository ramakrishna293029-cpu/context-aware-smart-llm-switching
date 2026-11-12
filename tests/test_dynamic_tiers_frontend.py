"""Tests for Task 5.1: Dynamic Tokens, Precedence Cleanup, normalizeTierKey Fix & Topology."""

from pathlib import Path
import re
import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
CSS_DIR = FRONTEND / "css"
JS_DIR = FRONTEND / "js"


def _extract_brace_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    assert idx != -1, f"Missing CSS block {marker}"
    brace_start = text.find("{", idx)
    assert brace_start != -1, f"Missing opening brace for {marker}"
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : pos + 1]
    raise AssertionError(f"Unclosed CSS block for {marker}")


def test_dynamic_tier_hue_tokens_in_both_themes():
    tokens_text = (CSS_DIR / "tokens.css").read_text(encoding="utf-8")
    dark_block = _extract_brace_block(tokens_text, '[data-theme="dark"]')
    light_block = _extract_brace_block(tokens_text, '[data-theme="light"]')
    dark_vars = set(re.findall(r"(--[\w-]+)\s*:", dark_block))
    light_vars = set(re.findall(r"(--[\w-]+)\s*:", light_block))

    # Existing tier tokens must still exist
    for i in range(1, 7):
        assert f"--tier-{i}" in dark_vars
        assert f"--tier-{i}-bg" in dark_vars
        assert f"--tier-{i}" in light_vars
        assert f"--tier-{i}-bg" in light_vars

    # Dynamic tier hue tokens (0 through 7)
    for i in range(8):
        assert f"--tier-hue-{i}" in dark_vars, f"Missing --tier-hue-{i} in dark theme"
        assert f"--tier-hue-{i}-bg" in dark_vars, f"Missing --tier-hue-{i}-bg in dark theme"
        assert f"--tier-hue-{i}" in light_vars, f"Missing --tier-hue-{i} in light theme"
        assert f"--tier-hue-{i}-bg" in light_vars, f"Missing --tier-hue-{i}-bg in light theme"


def test_css_classes_and_topology_styles():
    comp_text = (CSS_DIR / "components.css").read_text(encoding="utf-8")
    for i in range(8):
        assert f"tier-hue-{i}" in comp_text, f"Missing tier-hue-{i} class in components.css"

    topo_text = (CSS_DIR / "topology.css").read_text(encoding="utf-8")
    assert ".topology-add-tier-btn" in topo_text
    assert "max-height" in topo_text


def test_html_mount_points_and_cleanup():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert 'id="pipeline-node-pills"' in html, "Container must have id='pipeline-node-pills'"
    assert 'id="ribbon-drawer-grid"' in html, "Drawer grid must have id='ribbon-drawer-grid'"

    # Static hardcoded 6-tier pills removed
    assert 'id="pnode-tier_1"' not in html, "Hardcoded pnode-tier_1 must be removed"
    assert 'id="pnode-tier_6"' not in html, "Hardcoded pnode-tier_6 must be removed"
    assert 'id="dnode-tier_1"' not in html, "Hardcoded dnode-tier_1 must be removed"
    assert 'id="dnode-tier_6"' not in html, "Hardcoded dnode-tier_6 must be removed"

    # Static legacy tier overrides removed
    assert 'id="override-tier1"' not in html, "Static #override-tier1 must be removed"
    assert 'id="override-tier6"' not in html, "Static #override-tier6 must be removed"
    assert "Across dynamic tiers" in html or 'id="reg-tiers-sub"' in html


def test_store_and_api_tiers():
    store_text = (JS_DIR / "store.js").read_text(encoding="utf-8")
    assert "tiers:" in store_text, "AppStore must have tiers: []"
    assert "setTiers" in store_text, "store.js must export setTiers"

    api_text = (JS_DIR / "api.js").read_text(encoding="utf-8")
    for fn in ["getTiers", "addTier", "assignTierModel", "deleteTier", "restoreTier", "reorderTiers"]:
        assert fn in api_text, f"Missing {fn} in api.js"


def test_storage_stripped_legacy_tier_headers():
    storage_text = (JS_DIR / "storage.js").read_text(encoding="utf-8")
    assert "X-Tier1-Override" not in storage_text
    assert "X-Gemini-Tier1-Model" not in storage_text
    assert "X-Groq-Tier2-Model" not in storage_text
    assert "X-Fast-Model" not in storage_text
    assert "X-Powerful-Model" not in storage_text


def test_session_get_last_tier():
    session_text = (JS_DIR / "session.js").read_text(encoding="utf-8")
    assert "getLastTier" in session_text, "SessionManager must implement getLastTier()"


def test_utils_normalize_tier_and_hue_helpers():
    utils_text = (JS_DIR / "utils.js").read_text(encoding="utf-8")
    assert "applyTierHue" in utils_text, "utils.js must export applyTierHue"
    assert "buildTierPillHtml" in utils_text, "utils.js must export buildTierPillHtml"
    # Legacy guessing regexes must be gone
    assert 'lower.includes("flash-lite")' not in utils_text
    assert 'lower.includes("qwen")' not in utils_text
    assert 'lower.includes("120b")' not in utils_text
    assert 'lower.includes("3.8")' not in utils_text


def test_main_hydration_and_sticky_conversation_pin():
    main_text = (JS_DIR / "main.js").read_text(encoding="utf-8")
    assert "getTiers" in main_text, "main.js must call getTiers"
    assert "visibilitychange" in main_text, "main.js must listen to visibilitychange"
    assert "conversation_id:" in main_text, "main.js must send conversation_id in payload"


def test_tier_stack_builder_and_aria_model_picker():
    reg_text = (JS_DIR / "registry.js").read_text(encoding="utf-8")
    assert "renderTierStack" in reg_text, "registry.js must implement renderTierStack"
    assert "reorderTiers" in reg_text, "registry.js must support tier reordering"
    assert "deleteTier" in reg_text, "registry.js must support tier deletion"
    assert "restoreTier" in reg_text, "registry.js must support 6.5s undo restore"
    assert "assignTierModel" in reg_text, "registry.js must assign tier model"
    assert 'role="combobox"' in reg_text, "Model picker must use role='combobox'"
    assert "aria-autocomplete" in reg_text, "Model picker must declare aria-autocomplete"
    assert "aria-controls" in reg_text, "Model picker must declare aria-controls"
    assert "pareto_status" in reg_text, "registry.js must render pareto status badge"
    for dim in ["coding", "deep_reasoning", "math_logic", "fast_routine", "architecture_synthesis", "long_context", "agentic_tool_use", "creative_writing"]:
        assert dim in reg_text, f"Missing 8D capability dimension {dim} in registry.js"

    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert 'id="tier-stack-container"' in html, "index.html must have #tier-stack-container"
    assert 'id="auto-optimize-tiers-btn"' in html, "index.html must have #auto-optimize-tiers-btn"

    css = (CSS_DIR / "registry.css").read_text(encoding="utf-8")
    assert ".tier-card" in css
    assert ".model-picker" in css
    assert ".capability-bar" in css or ".capability-grid" in css


def test_auto_optimize_dialog_and_settings_surfaces():
    modals_text = (JS_DIR / "modals.js").read_text(encoding="utf-8")
    assert "openAutoOptimizeModal" in modals_text or "setupAutoOptimizeModal" in modals_text, "modals.js must implement Auto-Optimize dialog"
    assert "autoOptimizeTiers" in modals_text, "modals.js must call autoOptimizeTiers"

    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert 'id="auto-optimize-modal"' in html, "index.html must contain #auto-optimize-modal dialog"
    assert 'role="dialog"' in html or 'class="app-dialog"' in html

    api_text = (JS_DIR / "api.js").read_text(encoding="utf-8")
    assert "autoOptimizeTiers" in api_text, "api.js must export autoOptimizeTiers"
    assert "syncBenchmarks" in api_text, "api.js must export syncBenchmarks"
    assert "fetchBenchmarkSources" in api_text, "api.js must export fetchBenchmarkSources"


def test_benchmark_dynamic_baseline_and_attribution():
    bm_text = (JS_DIR / "benchmark.js").read_text(encoding="utf-8")
    assert "syncBenchmarks" in bm_text, "benchmark.js must support syncing benchmark sources"
    assert 'tier_6' not in bm_text or 'strongest' in bm_text or 'models' in bm_text, "benchmark.js must dynamically resolve baseline"

    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert 'id="bm-sync-sources-btn"' in html or 'id="benchmark-attribution-strip"' in html


def test_composer_chat_dashboard_dynamic_tiers():
    comp_text = (JS_DIR / "composer.js").read_text(encoding="utf-8")
    assert "activeSessionId" in comp_text, "composer.js must pass activeSessionId as conversation_id"
    assert "deadlineMs" in comp_text or "deadline_ms" in comp_text, "composer.js must pass deadline_ms"
    assert ".tier-pill--warn" in comp_text or "tier-pill--warn" in comp_text, "composer.js must use tier-pill--warn"

    chat_text = (JS_DIR / "chat.js").read_text(encoding="utf-8")
    assert "renderStarterCards" in chat_text or "STARTER_CARDS" in chat_text
    assert "applyTierHue" in chat_text, "chat.js must apply uniform tier hue"

    dash_text = (JS_DIR / "dashboard.js").read_text(encoding="utf-8")
    assert "renderBarChart" in dash_text

