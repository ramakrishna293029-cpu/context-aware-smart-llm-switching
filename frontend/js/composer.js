/**
 * @file composer.js
 * @description Prompt Composer, Strategy Mode Selector, Limits Popover & Pre-Send Route Preview.
 */

import {
  $,
  escapeHtml,
  formatMoney,
  formatTierBadge,
  formatTierName,
  normalizeTierKey,
  shortModelName,
  showToast,
} from "./utils.js";
import { AppStore, subscribeStore } from "./store.js";
import { deleteDocument, fetchRoutePreview, uploadDocuments } from "./api.js";

const MAX_ATTACHED_FILES = 10;
const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
const ALLOWED_DOC_EXTS = [".pdf", ".txt", ".md"];

export const STRATEGY_NAMES = {
  smart: "Balanced",
  linucb: "Balanced",
  smart_linucb: "Balanced",
  balanced: "Balanced",
  lowest_cost: "Lowest Cost",
  cost: "Lowest Cost",
  fastest: "Fastest",
  fast: "Fastest",
  highest_quality: "Best Quality",
  quality: "Best Quality",
  direct: "Lowest Cost",
};

export const ROUTING_MODES = [
  { id: "balanced", value: "balanced", label: "Balanced", short: "Balanced", title: "Balanced quality, speed, and cost" },
  { id: "lowest_cost", value: "lowest_cost", label: "Lowest Cost", short: "Save Cost", title: "Prefer lowest cost models that handle the task" },
  { id: "fastest", value: "fastest", label: "Fastest", short: "Fastest", title: "Minimize response latency" },
  { id: "highest_quality", value: "highest_quality", label: "Best Quality", short: "Quality", title: "Prefer top-capability frontier models" },
];

export const QUICK_PROMPTS = [
  { id: "semantic", label: "Explain semantic caching", query: "Summarize the primary benefits of semantic caching in 2 concise bullet points." },
  { id: "database", label: "SQL vs NoSQL tradeoff", query: "Compare relational databases and document stores for high-throughput write workloads." },
  { id: "cache", label: "Thread-safe Python LRU", query: "Write a thread-safe Python implementation of an LRU Cache with TTL expiration." },
  { id: "proof", label: "Prove sqrt(2) irrational", query: "Prove that the square root of 2 is irrational and explain why the argument generalizes." },
];

let _onSubmitCb = null;
let _onStopCb = null;
let _onStrategyCb = null;
let _onClearContextCb = null;
let _onInspectPreviewCb = null;
let _getLastModelIdCb = null;
let _getHistoryCb = null;
let _previewTimer = null;
let _previewAbort = null;
let _composerWired = false;

export function getPlatformShortcutInfo() {
  const isMac = typeof navigator !== "undefined" &&
    Boolean(
      navigator.userAgentData?.platform?.toLowerCase().includes("mac") ||
      /Mac|iPod|iPhone|iPad/.test(navigator.platform || navigator.userAgent)
    );
  return {
    isMac,
    modKey: isMac ? "Cmd" : "Ctrl",
    keySymbol: "Enter",
    sendShortcut: isMac ? "Cmd+Enter" : "Ctrl+Enter",
    sendTitle: "Send message (Enter to send, Shift+Enter for newline)",
    newlineHint: "Shift+Enter for newline",
    fullHint: "Enter to send · Shift+Enter newline",
  };
}

export function updateKeyboardShortcutIndicator() {
  const hint = $("kbd-shortcut-hint");
  if (hint) {
    hint.textContent = getPlatformShortcutInfo().fullHint;
  }
  const kbdChip = $("header-kbd-chip");
  if (kbdChip) {
    kbdChip.textContent = getPlatformShortcutInfo().isMac ? "Cmd+K" : "Ctrl+K";
  }
}

export function updateStrategyBadge(strategy = "balanced") {
  const label = STRATEGY_NAMES[strategy] || "Balanced";
  const badge = $("header-strategy-badge");
  if (badge) badge.textContent = label;
}

export function estimateClientTokens(text) {
  if (!text) return 0;
  const n = text.length;
  const sample = n <= 4096 ? text : text.slice(0, 3072) + text.slice(-1024);
  let dense = 0;
  for (let i = 0; i < sample.length; i++) {
    const ch = sample[i];
    if ("{}[]()<>:;.,\"'`=+-*/\\|&^%$#@!~_\n\t".includes(ch)) dense++;
  }
  const ratio = dense / sample.length;
  const cpt = ratio > 0.16 ? 2.7 : ratio > 0.09 ? 3.2 : 4.0;
  return Math.max(1, Math.round((n / cpt) * 1.15));
}

export function formatTokenCountShort(tokens) {
  const t = Number(tokens) || 0;
  if (t >= 1_000_000) return `${(t / 1_000_000).toFixed(2)}M`;
  if (t >= 1000) return `${(t / 1000).toFixed(1)}K`;
  return `${t}`;
}

export function getAttachedDocs() {
  return Array.isArray(AppStore.attachedDocs) ? AppStore.attachedDocs : [];
}

export function clearAttachedDocs(deleteFromServer = false) {
  const prev = getAttachedDocs();
  if (deleteFromServer) {
    prev.forEach((d) => {
      if (d?.doc_id && !d.uploading) {
        deleteDocument(d.doc_id).catch(() => {});
      }
    });
  }
  AppStore.attachedDocs = [];
  renderAttachmentTray();
  scheduleRoutePreview();
}

export function renderAttachmentTray() {
  const tray = $("attachment-tray");
  if (!tray) return;
  const docs = getAttachedDocs();
  if (!docs.length) {
    tray.innerHTML = "";
    tray.classList.add("hidden");
    return;
  }
  tray.classList.remove("hidden");
  tray.innerHTML = docs.map((d) => {
    const ext = escapeHtml((d.extension || ".txt").replace(/^\./, ""));
    const name = escapeHtml(d.filename || "document");
    const metaLabel = d.uploading
      ? "Uploading..."
      : (d.page_count > 1
          ? `${d.page_count}p · ${formatTokenCountShort(d.token_count)} tok`
          : `${formatTokenCountShort(d.token_count)} tok`);
    const docIdAttr = escapeHtml(d.doc_id || d.tempId || "");
    return `
      <div class="attachment-chip${d.uploading ? " is-loading" : ""}" data-doc-id="${docIdAttr}">
        <span class="attachment-chip-ext">${ext}</span>
        <span class="attachment-chip-name" title="${name}">${name}</span>
        <span class="attachment-chip-meta">${escapeHtml(metaLabel)}</span>
        <button type="button" class="attachment-chip-remove" data-remove-doc="${docIdAttr}" title="Remove attachment" aria-label="Remove ${name}">&times;</button>
      </div>`;
  }).join("");
}

export async function handleFilesSelected(fileList) {
  const incoming = Array.from(fileList || []);
  if (!incoming.length) return;
  const current = getAttachedDocs();
  if (current.length + incoming.length > MAX_ATTACHED_FILES) {
    showToast(`Maximum ${MAX_ATTACHED_FILES} attached documents allowed.`, "warn");
    return;
  }
  const validFiles = [];
  for (const f of incoming) {
    const lowName = String(f.name || "").toLowerCase();
    const okExt = ALLOWED_DOC_EXTS.some((ext) => lowName.endsWith(ext));
    if (!okExt) {
      showToast(`Skipped "${f.name}": only .pdf, .txt, and .md files are supported.`, "error");
      continue;
    }
    if (f.size > MAX_UPLOAD_BYTES) {
      showToast(`Skipped "${f.name}": file exceeds 50 MB size limit.`, "error");
      continue;
    }
    validFiles.push(f);
  }
  if (!validFiles.length) return;

  const placeholders = validFiles.map((f, idx) => ({
    tempId: `tmp_${Date.now()}_${idx}`,
    filename: f.name,
    extension: (f.name.match(/\.[^.]+$/) || [".txt"])[0].toLowerCase(),
    uploading: true,
    token_count: Math.max(1, Math.round(f.size / 4)),
    page_count: 1,
  }));
  AppStore.attachedDocs = [...current, ...placeholders];
  renderAttachmentTray();

  try {
    const res = await uploadDocuments(validFiles);
    const uploaded = Array.isArray(res?.documents) ? res.documents : [];
    const placeholderIds = new Set(placeholders.map((p) => p.tempId));
    const kept = getAttachedDocs().filter((d) => !placeholderIds.has(d.tempId));
    AppStore.attachedDocs = [...kept, ...uploaded];
    renderAttachmentTray();
    updateContextCounter(Math.floor((AppStore.sessions?.find((s) => s.id === AppStore.activeSessionId)?.messages?.length || 0) / 2));
    scheduleRoutePreview();
    if (uploaded.length) {
      const totTok = uploaded.reduce((s, d) => s + Number(d.token_count || 0), 0);
      showToast(`Attached ${uploaded.length} file(s) (~${formatTokenCountShort(totTok)} tokens)`, "success");
    }
  } catch (err) {
    const placeholderIds = new Set(placeholders.map((p) => p.tempId));
    AppStore.attachedDocs = getAttachedDocs().filter((d) => !placeholderIds.has(d.tempId));
    renderAttachmentTray();
    showToast(err?.message || "Document upload failed", "error");
  }
}

export function updateContextCounter(turns = 0) {
  const el = $("context-turn-count");
  if (!el) return;
  const count = Math.max(0, Number(turns) || 0);
  const query = ($("query-input")?.value || "").trim();
  const docTok = getAttachedDocs().reduce((acc, d) => acc + (d.uploading ? 0 : Number(d.token_count || 0)), 0);
  const tok = (query ? estimateClientTokens(query) : 0) + docTok;
  const tokSuffix = tok >= 500 || docTok > 0 ? ` · ~${formatTokenCountShort(tok)} tok` : "";
  el.textContent = `${count} ${count === 1 ? "turn" : "turns"}${tokSuffix}`;
}

export function setStreamingState(streaming) {
  AppStore.isStreaming = Boolean(streaming);
  const btn = $("send-stop-btn");
  const icon = $("send-btn-icon");
  if (btn) {
    btn.classList.toggle("is-streaming", Boolean(streaming));
    btn.title = streaming ? "Stop generating (Esc)" : "Send prompt (Enter)";
    btn.setAttribute("aria-label", streaming ? "Stop generating" : "Send prompt");
    btn.type = streaming ? "button" : "submit";
  }
  if (icon) {
    icon.innerHTML = streaming
      ? '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2" /></svg>'
      : '<svg width="16" height="16" aria-hidden="true"><use href="#i-send" /></svg>';
  }
}

export function autoResizeComposerInput() {
  const ta = $("query-input");
  if (!ta) return;
  ta.style.height = "auto";
  const maxH = 200;
  ta.style.height = `${Math.min(maxH, Math.max(26, ta.scrollHeight))}px`;
}

export function resetComposerInput() {
  const ta = $("query-input");
  if (ta) {
    ta.value = "";
    autoResizeComposerInput();
  }
  hideRoutePreview();
}

export function setComposerValue(text) {
  const ta = $("query-input");
  if (!ta) return;
  ta.value = text || "";
  autoResizeComposerInput();
  ta.focus();
  scheduleRoutePreview();
}

export function getComposerQuery() {
  return ($("query-input")?.value || "").trim();
}

export function getComposerStrategy() {
  return $("strategy-select")?.value || AppStore.strategy || "balanced";
}

export function renderComposerModePills(activeStrategy = "balanced") {
  const wrap = $("composer-mode-pills");
  const sel = $("strategy-select");
  if (sel) sel.value = activeStrategy;
  if (!wrap) return;

  wrap.innerHTML = ROUTING_MODES.map((m) => `
    <button
      type="button"
      class="composer-mode-pill${m.value === activeStrategy ? " active" : ""}"
      data-strategy="${escapeHtml(m.value)}"
      title="${escapeHtml(m.title)}"
      aria-pressed="${m.value === activeStrategy}"
    >${escapeHtml(m.short)}</button>
  `).join("");
}

export function setupQuickPromptChips() {
  const wrap = $("composer-quick-chips");
  if (!wrap) return;
  wrap.innerHTML = QUICK_PROMPTS.map((q) => `
    <button type="button" class="composer-chip" data-query="${escapeHtml(q.query)}">
      ${escapeHtml(q.label)}
    </button>
  `).join("");
}

function updateLimitsLabel() {
  const btn = $("limits-popover-btn");
  const label = $("limits-btn-label");
  const hasDeadline = Boolean(AppStore.deadlineMs);
  const hasBudget = Boolean(AppStore.maxBudgetUsd);
  if (btn) btn.classList.toggle("is-active", hasDeadline || hasBudget);
  if (!label) return;
  const parts = [];
  if (hasDeadline) parts.push(`${AppStore.deadlineMs}ms`);
  if (hasBudget) parts.push(`$${AppStore.maxBudgetUsd}`);
  label.textContent = parts.length ? parts.join(" · ") : "Limits";
}

export function hideRoutePreview() {
  clearTimeout(_previewTimer);
  _previewTimer = null;
  if (_previewAbort) {
    try { _previewAbort.abort(); } catch {}
    _previewAbort = null;
  }
  const bar = $("route-preview-bar");
  if (bar) bar.classList.add("hidden");
  AppStore.routePreview = null;
}

export async function triggerImmediateRoutePreview() {
  const query = getComposerQuery();
  if (!query) {
    hideRoutePreview();
    showToast("Type a prompt first to preview model selection", "info");
    return;
  }
  clearTimeout(_previewTimer);
  _previewTimer = null;
  await runRoutePreview(query);
}

function scheduleRoutePreview() {
  clearTimeout(_previewTimer);
  const query = getComposerQuery();
  const docs = getAttachedDocs().filter((d) => d && d.doc_id && !d.uploading);
  if ((!query || query.length < 4) && !docs.length) {
    hideRoutePreview();
    return;
  }
  _previewTimer = setTimeout(() => {
    runRoutePreview(query || "Summarize attached document");
  }, 320);
}

async function runRoutePreview(query) {
  if (_previewAbort) {
    try { _previewAbort.abort(); } catch {}
  }
  _previewAbort = new AbortController();

  const bar = $("route-preview-bar");
  const badge = $("route-preview-badge");
  const textEl = $("route-preview-text");
  if (!bar || !badge || !textEl) return;

  try {
    const history = typeof _getHistoryCb === "function" ? _getHistoryCb() : [];
    const histTokens = Array.isArray(history)
      ? history.reduce((acc, m) => acc + estimateClientTokens(m?.content || ""), 0)
      : 0;
    const docs = getAttachedDocs().filter((d) => d && d.doc_id && !d.uploading);
    const docIds = docs.map((d) => d.doc_id);
    const docTokens = docs.reduce((acc, d) => acc + Number(d.token_count || 0), 0);
    const estInTokens = estimateClientTokens(query) + histTokens + docTokens + 320;
    const previewQuery = query.length > 16000
      ? `${query.slice(0, 6144)}\n\n[...]\n\n${query.slice(-6144)}`
      : query;

    const data = await fetchRoutePreview({
      query: previewQuery,
      query_length: query.length,
      estimated_input_tokens: docIds.length ? undefined : estInTokens,
      history: query.length > 16000 ? [] : history,
      strategy: getComposerStrategy(),
      conversation_id: AppStore.activeSessionId || undefined,
      deadline_ms: AppStore.deadlineMs || undefined,
      max_budget_usd: AppStore.maxBudgetUsd || undefined,
      ...(docIds.length ? { document_ids: docIds } : {}),
    }, _previewAbort.signal);

    AppStore.routePreview = data;
    const selObj = typeof data.selected_model === "object" && data.selected_model !== null ? data.selected_model : null;
    const selId = selObj ? (selObj.model_id || selObj.name) : data.selected_model;
    const matchedCatalog = (AppStore.models || []).find(
      (m) =>
        m.model_id === selId ||
        m.endpoint_model === selId ||
        m.id === selId ||
        normalizeTierKey(m.tier) === normalizeTierKey(selObj?.tier || data.target_tier || selId)
    );
    const tierKey = normalizeTierKey(selObj?.tier || data.target_tier || data.tier || matchedCatalog?.tier || selId);
    const tierShort = formatTierBadge(tierKey);
    const model = shortModelName(selObj || data.selected_model || data.model);
    const prevModel = typeof _getLastModelIdCb === "function" ? _getLastModelIdCb() : null;
    const prevTierKey = prevModel ? normalizeTierKey(prevModel) : "";
    const prevTierShort = prevTierKey ? formatTierBadge(prevTierKey) : "";
    const isShift = Boolean(prevModel && selId && (prevModel !== selId || prevTierKey !== tierKey));
    const estLatVal = data.estimated_latency_ms ?? matchedCatalog?.expected_latency_ms ?? matchedCatalog?.avg_latency_ms;

    const estTokObj = typeof data.estimated_tokens === "object" && data.estimated_tokens !== null
      ? data.estimated_tokens
      : null;
    const inTokens = Number(estTokObj?.input_tokens ?? (typeof data.estimated_tokens === "number" ? data.estimated_tokens : 0));
    const outTokens = Number(estTokObj?.output_tokens ?? 0);
    const inPrice = Number(matchedCatalog?.input_price_per_mtok ?? matchedCatalog?.input_price_per_1m ?? matchedCatalog?.input_cost_per_1m ?? 0);
    const outPrice = Number(matchedCatalog?.output_price_per_mtok ?? matchedCatalog?.output_price_per_1m ?? matchedCatalog?.output_cost_per_1m ?? 0);
    const computedCost = matchedCatalog && (inTokens > 0 || outTokens > 0)
      ? (inTokens * inPrice) / 1_000_000 + (outTokens * outPrice) / 1_000_000
      : null;
    const estCostVal = data.estimated_cost_usd ?? computedCost;

    const costEst = estCostVal != null && Number.isFinite(estCostVal) ? `~${formatMoney(estCostVal)}` : "";
    const latEst = estLatVal != null && Number.isFinite(Number(estLatVal)) ? `~${Math.round(Number(estLatVal))} ms` : "";

    const ineligibleMap = data.eligibility?.ineligible_models;
    const ineligibleEntries = ineligibleMap && typeof ineligibleMap === "object" && !Array.isArray(ineligibleMap)
      ? Object.entries(ineligibleMap)
      : [];
    let excludedNote = "";
    if (ineligibleEntries.length > 0) {
      const [firstMid, firstReason] = ineligibleEntries[0];
      const exclSpec = (AppStore.models || []).find((m) => m.model_id === firstMid || m.id === firstMid);
      const exclLabel = exclSpec?.tier ? formatTierName(exclSpec.tier) : shortModelName(firstMid);
      excludedNote = ineligibleEntries.length === 1
        ? `${exclLabel} excluded (${firstReason})`
        : `${ineligibleEntries.length} models excluded (${exclLabel}: ${firstReason})`;
    }

    badge.dataset.tier = tierKey;
    badge.textContent = tierShort;

    bar.classList.remove("hidden", "is-shift", "is-warn");
    const tokLabel = inTokens >= 500 ? `~${formatTokenCountShort(inTokens)} tok` : "";
    const metricsPart = [tokLabel, costEst, latEst].filter(Boolean).join(" · ");
    const suffixParts = [metricsPart, excludedNote].filter(Boolean).join(" · ");
    const suffix = suffixParts ? ` · ${suffixParts}` : "";

    if (isShift) {
      bar.classList.add("is-shift");
      const shiftHeadline = prevTierShort && prevTierShort !== tierShort
        ? `Shift: ${prevTierShort} to ${tierShort} (${model})`
        : `Shift: ${shortModelName(prevModel)} to ${model}`;
      textEl.textContent = `${shiftHeadline}${suffix}`;
    } else {
      textEl.textContent = `Will route to ${tierShort} (${model})${suffix}`;
    }
  } catch (err) {
    if (err?.name === "AbortError") return;
    const elig = err?.eligibility || err?.payload?.detail?.eligibility || err?.payload?.eligibility || null;
    const rawMsg = (typeof err?.message === "string" && err.message !== "[object Object]" ? err.message : "")
      || err?.payload?.detail?.message
      || err?.payload?.message
      || "";
    const isConstraintErr =
      err?.status === 422 ||
      err?.status === 429 ||
      err?.status === 503 ||
      Boolean(elig && elig.eligible_count === 0) ||
      /budget|deadline|constraint|no eligible/i.test(rawMsg);

    if (isConstraintErr) {
      bar.classList.remove("hidden", "is-shift");
      bar.classList.add("is-warn");
      badge.className = "tier-pill tier-pill--warn";
      delete badge.dataset.tier;
      badge.textContent = "Limit";
      const excludedCount = elig?.ineligible_models && typeof elig.ineligible_models === "object"
        ? Object.keys(elig.ineligible_models).length
        : 0;
      const summary = rawMsg || (excludedCount
        ? `${excludedCount} models excluded by your budget or deadline cap.`
        : "Strict budget or deadline ruled out eligible models.");
      textEl.textContent = `${summary} — relax Limits to continue.`;
      if (elig) {
        AppStore.routePreview = { eligibility: elig, error: summary };
      }
    }
  }
}

export function setupComposer({
  onSubmit,
  onStop,
  onStrategyChange,
  onClearContext,
  onInspectPreview,
  getLastModelId,
  getHistory,
} = {}) {
  _onSubmitCb = onSubmit;
  _onStopCb = onStop;
  _onStrategyCb = onStrategyChange;
  _onClearContextCb = onClearContext;
  _onInspectPreviewCb = onInspectPreview;
  _getLastModelIdCb = getLastModelId;
  _getHistoryCb = getHistory;

  if (_composerWired || typeof document === "undefined") return;
  _composerWired = true;

  const form = $("composer-form");
  const ta = $("query-input");
  const pillsWrap = $("composer-mode-pills");
  const chipsWrap = $("composer-quick-chips");
  const sel = $("strategy-select");
  const sendStopBtn = $("send-stop-btn");
  const clearCtxBtn = $("clear-context-btn");
  const limitsBtn = $("limits-popover-btn");
  const limitsPopover = $("limits-popover");
  const deadlineSel = $("limit-deadline-select");
  const budgetSel = $("limit-budget-select");
  const clearLimitsBtn = $("clear-limits-btn");
  const closeLimitsBtn = $("close-limits-btn");
  const previewTriggerBtn = $("route-preview-trigger-btn");
  const explainBtn = $("route-preview-explain-btn");
  const attachBtn = $("attach-file-btn");
  const fileInput = $("file-upload-input");
  const tray = $("attachment-tray");
  const dropOverlay = $("dropzone-overlay");

  renderComposerModePills(AppStore.strategy || "balanced");
  updateStrategyBadge(AppStore.strategy || "balanced");
  setupQuickPromptChips();
  updateKeyboardShortcutIndicator();
  updateLimitsLabel();

  if (attachBtn && fileInput) {
    attachBtn.addEventListener("click", () => {
      if (AppStore.isStreaming) return;
      fileInput.click();
    });
    fileInput.addEventListener("change", async () => {
      if (fileInput.files?.length) {
        await handleFilesSelected(fileInput.files);
        fileInput.value = "";
      }
    });
  }

  if (tray) {
    tray.addEventListener("click", (e) => {
      const rem = e.target.closest("[data-remove-doc]");
      if (!rem) return;
      const docId = rem.getAttribute("data-remove-doc");
      if (!docId) return;
      const docs = getAttachedDocs();
      const targetDoc = docs.find((d) => (d.doc_id || d.tempId) === docId);
      AppStore.attachedDocs = docs.filter((d) => (d.doc_id || d.tempId) !== docId);
      renderAttachmentTray();
      updateContextCounter(Math.floor((AppStore.sessions?.find((s) => s.id === AppStore.activeSessionId)?.messages?.length || 0) / 2));
      scheduleRoutePreview();
      if (targetDoc?.doc_id && !targetDoc.uploading) {
        deleteDocument(targetDoc.doc_id).catch(() => {});
      }
    });
  }

  if (form) {
    let dragDepth = 0;
    form.addEventListener("dragenter", (e) => {
      if (!e.dataTransfer?.types?.includes("Files")) return;
      e.preventDefault();
      dragDepth++;
      form.classList.add("is-drag-over");
      dropOverlay?.classList.remove("hidden");
    });
    form.addEventListener("dragover", (e) => {
      if (!e.dataTransfer?.types?.includes("Files")) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
    });
    form.addEventListener("dragleave", (e) => {
      if (!e.dataTransfer?.types?.includes("Files")) return;
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        form.classList.remove("is-drag-over");
        dropOverlay?.classList.add("hidden");
      }
    });
    form.addEventListener("drop", async (e) => {
      if (!e.dataTransfer?.files?.length) return;
      e.preventDefault();
      dragDepth = 0;
      form.classList.remove("is-drag-over");
      dropOverlay?.classList.add("hidden");
      await handleFilesSelected(e.dataTransfer.files);
    });
  }

  const resolvedQueryForSubmit = () => {
    const q = getComposerQuery();
    if (q) return q;
    const readyDocs = getAttachedDocs().filter((d) => d && d.doc_id && !d.uploading);
    return readyDocs.length ? "Summarize the key points from the attached document(s)." : "";
  };

  if (ta) {
    ta.addEventListener("input", () => {
      autoResizeComposerInput();
      updateContextCounter(AppStore.sessions?.find((s) => s.id === AppStore.activeSessionId)?.messages?.length ? Math.floor(AppStore.sessions.find((s) => s.id === AppStore.activeSessionId).messages.length / 2) : 0);
      scheduleRoutePreview();
    });
    ta.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (AppStore.isStreaming) return;
        const q = resolvedQueryForSubmit();
        if (q) _onSubmitCb?.(q, getComposerStrategy());
      }
    });
  }

  if (form) {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (AppStore.isStreaming) {
        _onStopCb?.();
        return;
      }
      const q = resolvedQueryForSubmit();
      if (q) _onSubmitCb?.(q, getComposerStrategy());
    });
  }

  if (sendStopBtn) {
    sendStopBtn.addEventListener("click", (e) => {
      if (AppStore.isStreaming) {
        e.preventDefault();
        _onStopCb?.();
      }
    });
  }

  const applyStrategy = (val) => {
    AppStore.strategy = val;
    renderComposerModePills(val);
    updateStrategyBadge(val);
    _onStrategyCb?.(val);
    scheduleRoutePreview();
  };

  if (pillsWrap) {
    pillsWrap.addEventListener("click", (e) => {
      const btn = e.target.closest(".composer-mode-pill");
      if (!btn) return;
      const val = btn.getAttribute("data-strategy");
      if (val) applyStrategy(val);
    });
  }

  if (sel) {
    sel.addEventListener("change", () => applyStrategy(sel.value));
  }

  if (chipsWrap) {
    chipsWrap.addEventListener("click", (e) => {
      const chip = e.target.closest(".composer-chip");
      if (!chip) return;
      const q = chip.getAttribute("data-query");
      if (q) setComposerValue(q);
    });
  }

  if (clearCtxBtn) {
    clearCtxBtn.addEventListener("click", () => _onClearContextCb?.());
  }

  if (limitsBtn && limitsPopover) {
    limitsBtn.addEventListener("click", () => {
      const hidden = limitsPopover.classList.toggle("hidden");
      limitsBtn.setAttribute("aria-expanded", String(!hidden));
    });
  }

  if (closeLimitsBtn && limitsPopover) {
    closeLimitsBtn.addEventListener("click", () => {
      limitsPopover.classList.add("hidden");
      limitsBtn?.setAttribute("aria-expanded", "false");
    });
  }

  if (deadlineSel) {
    deadlineSel.addEventListener("change", () => {
      AppStore.deadlineMs = deadlineSel.value ? Number(deadlineSel.value) : null;
      updateLimitsLabel();
      scheduleRoutePreview();
    });
  }

  if (budgetSel) {
    budgetSel.addEventListener("change", () => {
      AppStore.maxBudgetUsd = budgetSel.value ? Number(budgetSel.value) : null;
      updateLimitsLabel();
      scheduleRoutePreview();
    });
  }

  if (clearLimitsBtn) {
    clearLimitsBtn.addEventListener("click", () => {
      AppStore.deadlineMs = null;
      AppStore.maxBudgetUsd = null;
      if (deadlineSel) deadlineSel.value = "";
      if (budgetSel) budgetSel.value = "";
      updateLimitsLabel();
      scheduleRoutePreview();
    });
  }

  if (previewTriggerBtn) {
    previewTriggerBtn.addEventListener("click", () => {
      triggerImmediateRoutePreview();
    });
  }

  if (explainBtn) {
    explainBtn.addEventListener("click", () => {
      if (AppStore.routePreview) {
        _onInspectPreviewCb?.(AppStore.routePreview, getComposerQuery());
      }
    });
  }

  subscribeStore("strategy", ({ value }) => {
    renderComposerModePills(value);
    updateStrategyBadge(value);
  });
}
