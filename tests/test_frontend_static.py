"""Static Frontend Hygiene, Architecture & Parity Verification Tests."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
CSS_DIR = FRONTEND / "css"
JS_DIR = FRONTEND / "js"

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
BANNED_GLYPHS_RE = re.compile(r"[◇⌫⇤◐⌕⚙◈↗▶•→]")

JS_COMMENT_PRESERVE_STRINGS_RE = re.compile(
    r"(`(?:\\[\s\S]|[^`\\])*`|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')"
    r"|(/\*[\s\S]*?\*/|//[^\n]*)"
)
JS_STRIP_COMMENTS_AND_STRINGS_RE = re.compile(
    r"/\*[\s\S]*?\*/|//[^\n]*|`(?:\\[\s\S]|[^`\\])*`|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'"
)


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


def test_no_legacy_dead_style_or_nomodule():
    assert not (FRONTEND / "style.css").exists(), "Dead frontend/style.css should be removed"
    assert not (FRONTEND / "app.js").exists(), "Dead frontend/app.js should be removed"
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert 'nomodule src="/static/app.js' not in html
    assert "css/layers.css" in html
    assert "css/components.css" in html


def test_css_zero_important_and_balanced_braces_and_valid_tokens():
    tokens_text = (CSS_DIR / "tokens.css").read_text(encoding="utf-8")
    defined_vars = set(re.findall(r"(--[\w-]+)\s*:", tokens_text))
    defined_vars.add("--meter-scale")

    for css_file in sorted(CSS_DIR.glob("*.css")):
        txt = css_file.read_text(encoding="utf-8")
        assert "!important" not in txt, f"Found !important in {css_file.name}"
        assert txt.count("{") == txt.count("}"), f"Unbalanced braces in {css_file.name}"
        used_vars = set(re.findall(r"var\((--[\w-]+)", txt))
        missing = sorted(used_vars - defined_vars)
        assert not missing, f"Undefined CSS vars in {css_file.name}: {missing}"

    dark_block = _extract_brace_block(tokens_text, '[data-theme="dark"]')
    light_block = _extract_brace_block(tokens_text, '[data-theme="light"]')
    dark_vars = set(re.findall(r"(--[\w-]+)\s*:", dark_block))
    light_vars = set(re.findall(r"(--[\w-]+)\s*:", light_block))

    required_theme_vars = {
        "--bg-app", "--bg-sidebar", "--bg-card", "--bg-elevated",
        "--text-primary", "--text-secondary", "--text-muted", "--text-inverse",
        "--accent-primary", "--accent-secondary",
        "--status-ok", "--status-warn", "--status-err",
        "--tier-1", "--tier-2", "--tier-3", "--tier-4", "--tier-5", "--tier-6",
    }
    assert not (required_theme_vars - dark_vars), f"Missing dark theme tokens: {sorted(required_theme_vars - dark_vars)}"
    assert not (required_theme_vars - light_vars), f"Missing light theme tokens: {sorted(required_theme_vars - light_vars)}"


def test_zero_inline_styles_and_accessible_dialogs_in_html():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'\sstyle\s*=\s*["\']', html), "Static style= attribute found in index.html"
    assert '<dialog id="settings-modal"' in html
    assert '<dialog id="inspector-modal"' in html
    assert '<dialog id="command-palette-dialog"' in html
    assert 'id="sr-status"' in html
    assert 'aria-live="polite"' in html

    symbols = re.findall(r"<symbol\s+id=", html)
    assert 6 <= len(symbols) <= 10, f"Expected 6-10 sprite symbols, found {len(symbols)}: {symbols}"

    assert not EMOJI_RE.search(html), "Decorative emoji found in index.html"
    assert not BANNED_GLYPHS_RE.search(html), "Banned Unicode HUD glyph found in index.html"


def test_js_hygiene_no_window_mutations_dialogs_or_template_styles():
    js_files = sorted(JS_DIR.rglob("*.js"))
    assert len(js_files) > 0

    for js_file in js_files:
        txt = js_file.read_text(encoding="utf-8")
        rel = js_file.relative_to(ROOT)

        # Preserve string & template literals while removing JS comments
        non_comment_js = JS_COMMENT_PRESERVE_STRINGS_RE.sub(
            lambda m: m.group(1) if m.group(1) else " ",
            txt,
        )
        # Strip both comments and string/template literals (including multiline backticks)
        code_clean = JS_STRIP_COMMENTS_AND_STRINGS_RE.sub(" ", txt)

        assert not re.search(r"\b(?:window|globalThis)\.[A-Za-z_$][\w$]*\s*=", non_comment_js), (
            f"Forbidden window/globalThis property mutation in {rel}"
        )
        assert not re.search(r"\b(?:window|globalThis)\s*\[\s*[\"'\`][^\"'\`]+[\"'\`]\s*\]\s*=", non_comment_js), (
            f"Forbidden window/globalThis bracket mutation in {rel}"
        )
        assert not re.search(r"\bObject\.assign\s*\(\s*(?:window|globalThis)\b", non_comment_js), (
            f"Forbidden Object.assign(window/globalThis, ...) in {rel}"
        )
        assert not re.search(r"(?<![.\w])(?:confirm|prompt|alert)\s*\(", code_clean), (
            f"Native browser dialog call found in {rel}"
        )
        assert not re.search(r'<[^>]*\sstyle\s*=\s*["\']', non_comment_js), (
            f"HTML template style= attribute found in {rel}"
        )
        assert not EMOJI_RE.search(non_comment_js), (
            f"UI emoji found in {rel}"
        )
        assert not BANNED_GLYPHS_RE.search(non_comment_js), (
            f"Banned Unicode HUD glyph found in {rel}"
        )


def test_single_sanitizer_and_uncertainty_fix():
    utils_txt = (JS_DIR / "utils.js").read_text(encoding="utf-8")
    chat_txt = (JS_DIR / "chat.js").read_text(encoding="utf-8")
    modals_txt = (JS_DIR / "modals.js").read_text(encoding="utf-8")

    assert "DOMPurify" in utils_txt and ".sanitize(" in utils_txt
    assert "DOMPurify" not in chat_txt, "Sanitizer should live only in utils.js"

    cfg_match = re.search(r"const\s+SANITIZE_CONFIG\s*=\s*\{[\s\S]*?\};", utils_txt)
    assert cfg_match, "SANITIZE_CONFIG missing in utils.js"
    cfg_block = cfg_match.group(0)
    tags_block = re.search(r"ALLOWED_TAGS\s*:\s*\[[\s\S]*?\]", cfg_block)
    attrs_block = re.search(r"ALLOWED_ATTR\s*:\s*\[[\s\S]*?\]", cfg_block)
    forbid_block = re.search(r"FORBID_ATTR\s*:\s*\[[\s\S]*?\]", cfg_block)
    assert tags_block and '"details"' in tags_block.group(0) and '"summary"' in tags_block.group(0)
    assert attrs_block and '"open"' in attrs_block.group(0)
    assert forbid_block and '"style"' in forbid_block.group(0)

    assert "factors.uncertainty ?? factors.exploration" in modals_txt


def test_canonical_fallback_models_match_backend_registry():
    from backend.app.registry import KNOWN_MODELS

    reg_js = (JS_DIR / "registry.js").read_text(encoding="utf-8")
    arr_match = re.search(r"export const CANONICAL_FALLBACK_MODELS\s*=\s*\[([\s\S]*?)\];", reg_js)
    assert arr_match, "CANONICAL_FALLBACK_MODELS array not found in registry.js"
    blocks = re.findall(r"\{[^{}]*\}", arr_match.group(1))
    assert len(blocks) >= 6

    for block in blocks:
        id_m = re.search(r'id:\s*"([^"]+)"', block)
        assert id_m, f"Missing id in model block: {block}"
        model_id = id_m.group(1)
        assert model_id in KNOWN_MODELS, f"Frontend model {model_id} missing from backend KNOWN_MODELS"
        vals = KNOWN_MODELS[model_id]
        # vals = (quality, reasoning, coding, input_price_per_1m, output_price_per_1m, latency_ms, max_context)

        def _num(field: str) -> float:
            m = re.search(rf"{field}:\s*([0-9]+(?:\.[0-9]+)?)", block)
            assert m, f"Missing {field} for {model_id} in registry.js"
            return float(m.group(1))

        assert _num("quality_score") == vals[0], f"quality_score mismatch for {model_id}"
        assert _num("reasoning_score") == vals[1], f"reasoning_score mismatch for {model_id}"
        assert _num("coding_score") == vals[2], f"coding_score mismatch for {model_id}"
        assert _num("input_price_per_1m") == vals[3], f"input_price_per_1m mismatch for {model_id}"
        assert _num("output_price_per_1m") == vals[4], f"output_price_per_1m mismatch for {model_id}"
        assert _num("avg_latency_ms") == vals[5], f"avg_latency_ms mismatch for {model_id}"
        assert _num("max_context_tokens") == vals[6], f"max_context_tokens mismatch for {model_id}"
        tier_m = re.search(r'tier:\s*"(tier_[1-6])"', block)
        assert tier_m, f"Missing/invalid tier for {model_id}"

    # Verify topology.js DEFAULT_TIER_SUMMARY prices & latencies align with KNOWN_MODELS
    topo_js = (JS_DIR / "topology.js").read_text(encoding="utf-8")
    topo_match = re.search(r"const DEFAULT_TIER_SUMMARY\s*=\s*\{([\s\S]*?)\};", topo_js)
    assert topo_match, "DEFAULT_TIER_SUMMARY not found in topology.js"
    topo_entries = re.findall(
        r'(tier_[1-6]):\s*\{\s*model:\s*"([^"]+)"[^}]*priceIn:\s*([0-9.]+)[^}]*latency:\s*(\d+)',
        topo_match.group(1),
    )
    assert len(topo_entries) == 6
    for tier_key, ep_model, price_in, lat in topo_entries:
        matched = [v for k, v in KNOWN_MODELS.items() if k.endswith(f":{ep_model}")]
        assert matched, f"Topology {tier_key} model {ep_model} missing from KNOWN_MODELS"
        assert float(price_in) == matched[0][3], f"Topology {tier_key} priceIn mismatch"
        assert int(lat) == matched[0][5], f"Topology {tier_key} latency mismatch"
