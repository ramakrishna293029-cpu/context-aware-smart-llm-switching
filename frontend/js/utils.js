/**
 * @file utils.js
 * @description Canonical DOM helpers, Markdown/KaTeX sanitization, humanized formatting,
 * clipboard delegation, and accessible undo toasts.
 */

import { AppStore } from "./store.js";
import { sessionManager } from "./session.js";
import { CANONICAL_FALLBACK_MODELS } from "./registry.js";

export const $ = (id) => {
  if (!id) return null;
  if (typeof id !== "string") return id;
  const cleanId = id.startsWith("#") ? id.slice(1) : id;
  return document.getElementById(cleanId);
};

export const $$ = (sel, parent = document) => {
  if (!sel) return [];
  const root = parent || document;
  return root.querySelectorAll(sel);
};

export function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

const SANITIZE_CONFIG = {
  ALLOWED_TAGS: [
    "p", "br", "strong", "em", "b", "i", "code", "pre", "blockquote",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "table", "thead", "tbody",
    "tr", "th", "td", "hr", "a", "div", "span", "button", "svg", "use",
    "details", "summary",
    "math", "semantics", "mrow", "mi", "mn", "mo", "mfrac", "msqrt", "mroot",
    "msup", "msub", "msubsup", "munder", "mover", "munderover", "mtable",
    "mtr", "mtd", "mtext", "mspace", "annotation",
  ],
  ALLOWED_ATTR: [
    "class", "href", "target", "rel", "title", "type", "aria-label",
    "aria-hidden", "aria-expanded", "aria-controls", "aria-describedby",
    "role", "open", "viewBox", "display", "mathvariant", "columnspacing",
    "rowspacing", "xmlns", "encoding",
  ],
  FORBID_ATTR: ["style", "onerror", "onload", "onclick"],
};

let _trustedHtmlPolicy = null;
function getTrustedPolicy() {
  if (_trustedHtmlPolicy !== null) return _trustedHtmlPolicy;
  if (typeof window !== "undefined" && window.trustedTypes?.createPolicy) {
    try {
      _trustedHtmlPolicy = window.trustedTypes.createPolicy("smartllm-markdown", {
        createHTML: (dirty) => dirty,
      });
    } catch {
      _trustedHtmlPolicy = false;
    }
  } else {
    _trustedHtmlPolicy = false;
  }
  return _trustedHtmlPolicy;
}

export function sanitizeHtml(rawHtml) {
  if (!rawHtml) return "";
  const purifier = typeof window !== "undefined" ? window.DOMPurify : globalThis.DOMPurify;
  let clean = rawHtml;
  if (purifier && typeof purifier.sanitize === "function") {
    clean = purifier.sanitize(rawHtml, SANITIZE_CONFIG);
  }
  const policy = getTrustedPolicy();
  return policy ? policy.createHTML(clean) : clean;
}

function _protectMath(text) {
  const placeholders = [];
  let s = String(text);

  // 1. Block math: $$...$$ and \[...\]
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (_m, formula) => {
    const id = `___MATH_BLOCK_${placeholders.length}___`;
    placeholders.push({ formula, display: true });
    return id;
  });
  s = s.replace(/\\\[([\s\S]+?)\\\]/g, (_m, formula) => {
    const id = `___MATH_BLOCK_${placeholders.length}___`;
    placeholders.push({ formula, display: true });
    return id;
  });

  // 2. Inline math: \(...\)
  s = s.replace(/\\\(([\s\S]+?)\\\)/g, (_m, formula) => {
    const id = `___MATH_INLINE_${placeholders.length}___`;
    placeholders.push({ formula, display: false });
    return id;
  });

  // 3. Fallback bracket math blocks: e.g. [ \sqrt{2} = \frac{p}{q} ]
  s = s.replace(/(?:^|\n)\s*\[\s*(\\[a-zA-Z]+[\s\S]*?)\s*\](?:\s*(?:\n|$))/g, (_m, formula) => {
    const id = `\n\n___MATH_BLOCK_${placeholders.length}___\n\n`;
    placeholders.push({ formula, display: true });
    return id;
  });

  // 4. Fallback parenthesis inline math: e.g. (\sqrt{2})
  s = s.replace(/(?:^|\s|\()\(\s*(\\[a-zA-Z]+[^\)]*?)\s*\)/g, (match, formula) => {
    const id = `___MATH_INLINE_${placeholders.length}___`;
    placeholders.push({ formula, display: false });
    return match.startsWith(" ") ? ` ${id}` : id;
  });

  // 5. Standard inline math: $...$ (ignoring standalone currency like $10 or $0.50)
  s = s.replace(/(^|[^\\])\$([^\$\n]+?)\$/g, (match, prefix, formula) => {
    if (/^\s*\d+([.,]\d+)?\s*$/.test(formula)) return match;
    const id = `___MATH_INLINE_${placeholders.length}___`;
    placeholders.push({ formula, display: false });
    return `${prefix}${id}`;
  });

  return { text: s, placeholders };
}

function _restoreMath(html, placeholders) {
  if (!placeholders || placeholders.length === 0) return html;
  const katexLib = typeof window !== "undefined" ? window.katex : globalThis.katex;

  return html.replace(/___MATH_(BLOCK|INLINE)_(\d+)___/g, (match, type, indexStr) => {
    const idx = parseInt(indexStr, 10);
    const item = placeholders[idx];
    if (!item) return match;
    const isDisplay = item.display;
    const formula = item.formula.trim();

    if (katexLib && typeof katexLib.renderToString === "function") {
      try {
        return katexLib.renderToString(formula, {
          displayMode: isDisplay,
          throwOnError: false,
        });
      } catch (err) {
        console.warn("KaTeX renderToString error:", err);
      }
    }
    return isDisplay
      ? `<div class="katex-display-fallback">\\[${escapeHtml(formula)}\\]</div>`
      : `<span class="katex-inline-fallback">\\(${escapeHtml(formula)}\\)</span>`;
  });
}

let _cachedMarkedRenderer = null;
let _cachedMarkedLib = null;

function _getMarkedInstance(markedLib) {
  if (_cachedMarkedLib === markedLib && _cachedMarkedRenderer) {
    return markedLib;
  }
  const renderer = new markedLib.Renderer();
  renderer.code = function (codeOrToken, infoString) {
    let code = codeOrToken;
    let lang = infoString;
    if (typeof codeOrToken === "object" && codeOrToken !== null) {
      code = codeOrToken.text || "";
      lang = codeOrToken.lang || "";
    }
    const language = (lang || "code").trim();
    return `<div class="code-block-wrap">
      <div class="code-block-header">
        <span class="code-lang-tag">${escapeHtml(language)}</span>
        <button type="button" class="btn-copy-code" title="Copy code" aria-label="Copy code">Copy</button>
      </div>
      <pre class="code-block-pre"><code class="language-${escapeHtml(language)}">${escapeHtml(code)}</code></pre>
    </div>`;
  };

  markedLib.setOptions({
    renderer,
    gfm: true,
    breaks: true,
  });

  _cachedMarkedLib = markedLib;
  _cachedMarkedRenderer = renderer;
  return markedLib;
}

/**
 * Formats complete Markdown text into sanitized HTML with clean code blocks and rendered math.
 * @param {string} text
 * @returns {string}
 */
export function formatMarkdown(text) {
  if (!text) return "";
  try {
    const markedLib = typeof window !== "undefined" ? window.marked : globalThis.marked;
    if (markedLib) {
      _getMarkedInstance(markedLib);

      const { text: protectedText, placeholders } = _protectMath(String(text));
      const rawHtml = markedLib.parse(protectedText);
      const cleanHtml = sanitizeHtml(rawHtml);
      return _restoreMath(cleanHtml, placeholders);
    }
  } catch (err) {
    console.warn("Markdown parse failed:", err);
  }
  return `<p>${escapeHtml(text).replace(/\n/g, "<br>")}</p>`;
}

/**
 * Fence-safe streaming Markdown renderer: balances unclosed triple-backtick fences
 * so partial code blocks stay cleanly structured while tokens stream.
 * @param {string} partialText
 * @returns {string}
 */
export function formatStreamingMarkdown(partialText) {
  if (!partialText) return "";
  const str = String(partialText);
  const fenceMatches = str.match(/```/g);
  const needsClosingFence = fenceMatches && fenceMatches.length % 2 === 1;
  return formatMarkdown(needsClosingFence ? `${str}\n\`\`\`` : str);
}

export function _renderMathInElement(elem) {
  if (!elem) return;
  try {
    const renderFn = typeof window !== "undefined" ? window.renderMathInElement : globalThis.renderMathInElement;
    if (typeof renderFn === "function") {
      renderFn(elem, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }
  } catch (e) {
    console.warn("KaTeX render failed:", e);
  }
}

export function smoothScrollToBottom(container, isUserScrolledUp = false) {
  if (!container || isUserScrolledUp) return;
  if (typeof container.scrollTo === "function") {
    container.scrollTo({ top: container.scrollHeight, behavior: "smooth" });
  } else {
    container.scrollTop = container.scrollHeight;
  }
}

function _copyFallback(text) {
  if (typeof document === "undefined") return false;
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.className = "sr-only";
  ta.setAttribute("aria-hidden", "true");
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  document.body.removeChild(ta);
  return ok;
}

export async function copyToClipboard(text) {
  if (!text) return false;
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      return _copyFallback(text);
    }
  }
  return _copyFallback(text);
}

let _codeCopyHandlerInitialized = false;
export function setupCodeCopyHandler() {
  if (typeof document === "undefined" || _codeCopyHandlerInitialized) return;
  _codeCopyHandlerInitialized = true;

  document.addEventListener("click", async (e) => {
    const copyBtn = e.target.closest(".btn-copy-code");
    if (!copyBtn) return;

    const wrap = copyBtn.closest(".code-block-wrap");
    const codeElem = wrap ? wrap.querySelector("code") : null;
    const textToCopy = codeElem ? (codeElem.innerText || codeElem.textContent || "") : "";
    if (!textToCopy) return;

    const success = await copyToClipboard(textToCopy);
    if (success) {
      const prevText = copyBtn.textContent;
      copyBtn.textContent = "Copied";
      copyBtn.classList.add("copied");
      setTimeout(() => {
        copyBtn.textContent = prevText || "Copy";
        copyBtn.classList.remove("copied");
      }, 1800);
      showToast("Code copied", "success");
    } else {
      showToast("Couldn't copy code", "error");
    }
  });
}

/**
 * Displays a calm toast notification, optionally with an inline Undo action button.
 * @param {string} message
 * @param {"info"|"success"|"error"|"warning"} [type="info"]
 * @param {{ actionLabel?: string, onAction?: () => void, duration?: number }} [options]
 */
export function showToast(message, type = "info", options = {}) {
  if (typeof document === "undefined") return;

  let container = $("toast-container") || document.querySelector(".toast-container");
  if (!container) {
    container = document.createElement("div");
    container.id = "toast-container";
    container.className = "toast-container";
    document.body.appendChild(container);
  }

  const toast = document.createElement("div");
  toast.className = `toast toast--${type}`;
  toast.setAttribute("role", "status");
  toast.setAttribute("aria-live", "polite");

  const textSpan = document.createElement("span");
  textSpan.textContent = message;
  toast.appendChild(textSpan);

  let dismissed = false;
  const dismiss = () => {
    if (dismissed) return;
    dismissed = true;
    toast.remove();
  };

  if (options?.actionLabel && typeof options?.onAction === "function") {
    const actionBtn = document.createElement("button");
    actionBtn.type = "button";
    actionBtn.className = "toast-undo-btn";
    actionBtn.textContent = options.actionLabel;
    actionBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      clearTimeout(timer);
      dismiss();
      options.onAction();
    });
    toast.appendChild(actionBtn);
  }

  container.appendChild(toast);

  const duration = options?.duration || (options?.actionLabel ? 6500 : 3000);
  const timer = setTimeout(dismiss, duration);

  toast.addEventListener("click", () => {
    clearTimeout(timer);
    dismiss();
  });
}

const _wiredHelpTipRoots = typeof WeakSet !== "undefined" ? new WeakSet() : null;
const _activeHelpTipRoots = new Set();
let _helpTipGlobalWired = false;
let _helpTipSeq = 0;

function closeAllHelpTips(root = document, exceptPop = null) {
  if (!root || typeof root.querySelectorAll !== "function") return;
  root.querySelectorAll(".help-tip-popover, .help-popover-card").forEach((pop) => {
    if (pop !== exceptPop) pop.classList.add("hidden");
  });
  root.querySelectorAll('[data-action="toggle-help-tip"]').forEach((btn) => {
    const wrap = btn.closest(".help-tip-wrap, .help-popover-wrap");
    const pop = wrap?.querySelector(".help-tip-popover, .help-popover-card");
    if (!pop || pop !== exceptPop) {
      btn.setAttribute("aria-expanded", "false");
    }
  });
}

/**
 * Builds an accessible inline `?` explainer trigger + popover without native title tooltips.
 * @param {string} title
 * @param {string} [text=""]
 * @returns {string}
 */
export function buildHelpTipHtml(title, text = "") {
  const safeTitle = escapeHtml(title || "Help");
  const safeText = escapeHtml(text || title || "");
  const tipId = `help-tip-${++_helpTipSeq}`;
  const bodyHtml = text && title
    ? `<strong>${safeTitle}</strong><span>${safeText}</span>`
    : `<span>${safeText}</span>`;
  return `<span class="help-tip-wrap help-popover-wrap"><button type="button" class="helper-tip" data-action="toggle-help-tip" aria-expanded="false" aria-controls="${tipId}" aria-label="Explain ${safeTitle}">?</button><span id="${tipId}" class="help-tip-popover help-popover-card hidden" role="tooltip">${bodyHtml}</span></span>`;
}

/**
 * Wires click and Escape-key delegation for `?` help tip popovers inside `rootEl`.
 * Idempotent per root element.
 * @param {HTMLElement|Document} [rootEl=document]
 */
export function setupHelpTipDelegation(rootEl = document) {
  if (!rootEl || typeof rootEl.addEventListener !== "function") return;
  if (_wiredHelpTipRoots?.has(rootEl)) return;
  _wiredHelpTipRoots?.add(rootEl);
  _activeHelpTipRoots.add(rootEl);

  rootEl.addEventListener("click", (e) => {
    const btn = e.target?.closest?.('[data-action="toggle-help-tip"]');
    if (!btn) {
      if (!e.target?.closest?.(".help-tip-popover, .help-popover-card")) {
        closeAllHelpTips(rootEl);
      }
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    const wrap = btn.closest(".help-tip-wrap, .help-popover-wrap");
    const pop = wrap?.querySelector(".help-tip-popover, .help-popover-card");
    if (!pop) return;
    const willOpen = pop.classList.contains("hidden");
    closeAllHelpTips(rootEl, willOpen ? pop : null);
    pop.classList.toggle("hidden", !willOpen);
    btn.setAttribute("aria-expanded", String(willOpen));
  });

  if (typeof document !== "undefined" && !_helpTipGlobalWired) {
    _helpTipGlobalWired = true;
    document.addEventListener("click", (e) => {
      if (e.target?.closest?.('[data-action="toggle-help-tip"], .help-tip-popover, .help-popover-card')) {
        return;
      }
      for (const r of _activeHelpTipRoots) {
        closeAllHelpTips(r);
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      let closedAny = false;
      for (const r of _activeHelpTipRoots) {
        const openBtn = r?.querySelector?.('[data-action="toggle-help-tip"][aria-expanded="true"]');
        if (openBtn) {
          closeAllHelpTips(r);
          openBtn.focus?.();
          closedAny = true;
        } else {
          closeAllHelpTips(r);
        }
      }
      if (closedAny) {
        e.stopPropagation();
      }
    });
  }
}

let _pointerFeedbackInitialized = false;
export function initPointerFeedback(root = document) {
  if (typeof document === "undefined" || _pointerFeedbackInitialized) return;
  _pointerFeedbackInitialized = true;

  const targetSelector = "button, [role='button'], .btn, .composer-mode-pill, .btn-copy-code";
  root.addEventListener("pointerdown", (e) => {
    const target = e.target.closest(targetSelector);
    if (!target) return;
    target.classList.add("is-pressed");
    const restore = () => {
      target.classList.remove("is-pressed");
      window.removeEventListener("pointerup", restore);
      window.removeEventListener("pointercancel", restore);
    };
    window.addEventListener("pointerup", restore, { once: true });
    window.addEventListener("pointercancel", restore, { once: true });
  }, { passive: true });
}

/**
 * Applies tier-hue-0..7 CSS class and data-tier-hue attribute without inline styles.
 * @param {HTMLElement} element
 * @param {number|string|Object} tierIndexOrKey
 */
export function applyTierHue(element, tierIndexOrKey) {
  if (!element || !element.classList) return;
  for (let i = 0; i < 8; i++) {
    element.classList.remove(`tier-hue-${i}`);
  }
  let num = 1;
  if (typeof tierIndexOrKey === "number" && Number.isFinite(tierIndexOrKey)) {
    num = tierIndexOrKey >= 1 ? tierIndexOrKey : 1;
  } else if (typeof tierIndexOrKey === "string") {
    const m = tierIndexOrKey.match(/(?:tier[_\s-]*|t)?(\d+)/i);
    if (m) {
      num = parseInt(m[1], 10);
    }
  } else if (tierIndexOrKey && typeof tierIndexOrKey === "object") {
    const raw = tierIndexOrKey.tier_order || tierIndexOrKey.tier_id || tierIndexOrKey.tier;
    return applyTierHue(element, raw);
  }
  const idx = Math.max(0, (num - 1) % 8);
  element.classList.add(`tier-hue-${idx}`);
  element.dataset.tierHue = String(idx);
}

/**
 * Builds HTML for a tier badge pill using CSS classes without inline styles.
 * @param {string} tierKey
 * @param {string} [label]
 * @param {Object} [options]
 * @returns {string}
 */
export function buildTierPillHtml(tierKey, label = "", options = {}) {
  const norm = normalizeTierKey(tierKey);
  const m = norm.match(/^tier_(\d+)$/);
  const num = m ? parseInt(m[1], 10) : 1;
  const idx = (num - 1) % 8;
  const displayLabel = label || formatTierBadge(norm);
  const extraClasses = options.extraClasses ? ` ${options.extraClasses}` : "";
  const attrs = options.attrs ? ` ${options.attrs}` : "";
  return `<span class="tier-pill tier-hue-${idx}${extraClasses}" data-tier="${norm}" data-tier-hue="${idx}"${attrs}>${escapeHtml(displayLabel)}</span>`;
}

export function normalizeTierKey(rawTier) {
  if (!rawTier) return "tier_1";
  const val = typeof rawTier === "object"
    ? (rawTier.tier_id || rawTier.tier || rawTier.target_tier || rawTier.model_id || rawTier.endpoint_model || rawTier.name || "")
    : rawTier;
  const key = String(val).trim();
  if (!key) return "tier_1";

  // Direct tier pattern match (e.g. "tier_1", "tier_7", "tier-2", "t4", "Tier 3")
  const mDirect = key.match(/^(?:tier[_\s-]*|t)(\d+)$/i);
  if (mDirect) {
    return `tier_${mDirect[1]}`;
  }

  // 1. Check AppStore.tiers
  const storeTiers = Array.isArray(AppStore?.tiers) ? AppStore.tiers : [];
  for (const t of storeTiers) {
    if (!t) continue;
    if (
      t.tier_id === key ||
      t.endpoint_model === key ||
      t.model_id === key ||
      (t.endpoint_model && (key.endsWith(`:${t.endpoint_model}`) || t.endpoint_model === key.split(":").pop())) ||
      (t.custom_alias && t.custom_alias === key) ||
      (t.display_label && t.display_label === key)
    ) {
      const matchT = String(t.tier_id).match(/^(?:tier[_\s-]*|t)?(\d+)$/i);
      return matchT ? `tier_${matchT[1]}` : (t.tier_id || "tier_1");
    }
  }

  // 2. Check AppStore.models
  const storeModels = Array.isArray(AppStore?.models) ? AppStore.models : [];
  for (const m of storeModels) {
    if (!m) continue;
    if (
      m.id === key ||
      m.model_id === key ||
      m.endpoint_model === key ||
      m.name === key ||
      (m.id && (key.endsWith(`:${m.id}`) || m.id.endsWith(`:${key}`))) ||
      (m.endpoint_model && (key.endsWith(`:${m.endpoint_model}`) || m.endpoint_model === key.split(":").pop()))
    ) {
      if (m.tier) {
        const matchM = String(m.tier).match(/^(?:tier[_\s-]*|t)?(\d+)$/i);
        return matchM ? `tier_${matchM[1]}` : m.tier;
      }
    }
  }

  // 3. Check canonical fallback models by model_id
  const fallbackList = Array.isArray(CANONICAL_FALLBACK_MODELS) ? CANONICAL_FALLBACK_MODELS : [];
  for (const fb of fallbackList) {
    if (!fb) continue;
    if (
      fb.id === key ||
      fb.name === key ||
      (fb.id && (fb.id.endsWith(`:${key}`) || key.endsWith(`:${fb.id}`))) ||
      (fb.endpoint_model && fb.endpoint_model === key)
    ) {
      if (fb.tier) return fb.tier;
    }
  }

  // 4. Fall back to sessionManager.getLastTier()
  try {
    if (sessionManager && typeof sessionManager.getLastTier === "function") {
      const last = sessionManager.getLastTier();
      if (last && typeof last === "string" && last !== "tier_1") {
        const matchLast = last.match(/^(?:tier[_\s-]*|t)?(\d+)$/i);
        if (matchLast) return `tier_${matchLast[1]}`;
      }
    }
  } catch {}

  // 5. If specific tier format match (e.g. "tier_3", "t3", "3")
  const matchNum = key.match(/^(?:tier[_\s-]*|t)?(\d+)$/i);
  if (matchNum) {
    return `tier_${matchNum[1]}`;
  }

  return "tier_1";
}

export function formatTierBadge(rawTier) {
  const norm = normalizeTierKey(rawTier);
  const num = norm.replace("tier_", "");
  return `T${num}`;
}

export function formatTierName(rawTier) {
  const norm = normalizeTierKey(rawTier);
  const num = norm.replace("tier_", "");
  return `Tier ${num}`;
}

export function formatMoney(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "$0.00";
  if (n === 0) return "$0.00";
  if (Math.abs(n) < 0.0001) return `$${n.toFixed(6)}`;
  if (Math.abs(n) < 0.01) return `$${n.toFixed(4)}`;
  return `$${n.toFixed(2)}`;
}

export function formatLatency(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

export function shortModelName(modelId) {
  if (!modelId) return "Unknown model";
  const raw = typeof modelId === "object"
    ? (modelId.endpoint_model || modelId.model_name || modelId.name || modelId.model_id || "Unknown model")
    : modelId;
  let s = String(raw).replace(/\s*\(Tier\s*\d+[^)]*\)\s*$/i, "").trim();
  const slashIdx = s.lastIndexOf("/");
  if (slashIdx !== -1) s = s.slice(slashIdx + 1);
  const colonIdx = s.indexOf(":");
  if (colonIdx !== -1) s = s.slice(colonIdx + 1);
  return s || "Unknown model";
}

function formatEligibilityDetail(eligibility) {
  if (!eligibility || typeof eligibility !== "object") return "";
  const inelig = eligibility.ineligible_models;
  if (!inelig || typeof inelig !== "object") return "";
  const entries = Array.isArray(inelig)
    ? inelig.map((item) => (typeof item === "string" ? item : `${item.model_id || "model"}: ${item.reason || "excluded"}`))
    : Object.entries(inelig).map(([mid, reason]) => `${mid}: ${reason}`);
  return entries.join("; ");
}

/**
 * Translates raw internal router error/fallback strings into plain English + next step.
 */
export function humanizeError(err) {
  const status = Number(err?.status || err?.payload?.status || 0);
  const eligibility = err?.eligibility || err?.payload?.detail?.eligibility || err?.payload?.eligibility || null;
  let rawMessage = "Unknown request error";
  if (typeof err === "string") {
    rawMessage = err;
  } else if (typeof err?.message === "string" && err.message !== "[object Object]") {
    rawMessage = err.message;
  } else if (typeof err?.payload?.detail === "string") {
    rawMessage = err.payload.detail;
  } else if (Array.isArray(err?.payload?.detail)) {
    rawMessage = err.payload.detail.map((d) => d.msg || d.message || JSON.stringify(d)).join("; ");
  } else if (err?.payload?.detail?.message) {
    rawMessage = err.payload.detail.message;
  }

  const eligSummary = formatEligibilityDetail(eligibility);
  const rawParts = [];
  if (status) rawParts.push(`HTTP ${status}`);
  if (rawMessage) rawParts.push(rawMessage);
  if (eligSummary && !rawMessage.includes(eligSummary)) rawParts.push(`Excluded: ${eligSummary}`);
  const rawDetail = rawParts.join(" — ");

  if (err?.name === "AbortError" || /abort|cancel/i.test(rawMessage)) {
    return {
      title: "Generation stopped",
      detail: "You paused the stream early.",
      action: null,
      actionLabel: null,
      secondaryAction: null,
      secondaryActionLabel: null,
      rawDetail: "",
    };
  }
  if (status === 401 || status === 403 || /401|403|api[_\s-]*key|unauthorized|authentication|missing.*key/i.test(rawMessage)) {
    return {
      title: "Provider API key needed or invalid",
      detail: "Add or test your Gemini, Groq, OpenAI, or OpenRouter key in Settings to run live requests.",
      action: "settings",
      actionLabel: "Check API key",
      secondaryAction: "fastest",
      secondaryActionLabel: "Retry with fastest",
      rawDetail,
    };
  }
  if (eligibility || /budget|deadline|constraint|no eligible/i.test(rawMessage)) {
    return {
      title: "No model fit your latency or budget limit",
      detail: "Relax your response speed target or per-request budget cap, or retry with the fastest tier.",
      action: "limits",
      actionLabel: "Adjust Limits",
      secondaryAction: "fastest",
      secondaryActionLabel: "Retry with fastest",
      rawDetail,
    };
  }
  if (status === 422 || /422|unprocessable|validation|too long|schema/i.test(rawMessage)) {
    return {
      title: "Input prompt exceeds limit or is invalid",
      detail: rawMessage || "The prompt exceeds the maximum allowed size or format requirements.",
      action: "retry",
      actionLabel: "Shorten Prompt",
      secondaryAction: null,
      secondaryActionLabel: null,
      rawDetail,
    };
  }
  if (status === 429 || /429|rate[_\s-]*limit|quota|too many requests/i.test(rawMessage)) {
    return {
      title: "Provider rate limit reached",
      detail: "The selected model hit its temporary request cap. Retry now or switch to the fastest available tier.",
      action: "retry",
      actionLabel: "Retry Request",
      secondaryAction: "fastest",
      secondaryActionLabel: "Retry with fastest",
      rawDetail,
    };
  }
  if (status === 503 || status === 502 || status === 504 || /503|502|504|network|failed to fetch|timeout|unavailable|connection/i.test(rawMessage)) {
    return {
      title: "Model provider temporarily unavailable",
      detail: "The upstream engine or network timed out. Retry with the fastest tier or adjust your routing limits.",
      action: "retry",
      actionLabel: "Retry Request",
      secondaryAction: "fastest",
      secondaryActionLabel: "Retry with fastest",
      rawDetail,
    };
  }
  return {
    title: "Couldn't complete response",
    detail: rawMessage || "The request could not be completed. Retry or switch to the fastest tier.",
    action: "retry",
    actionLabel: "Retry Request",
    secondaryAction: "fastest",
    secondaryActionLabel: "Retry with fastest",
    rawDetail,
  };
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      setupCodeCopyHandler();
      initPointerFeedback();
    });
  } else {
    setupCodeCopyHandler();
    initPointerFeedback();
  }
}
