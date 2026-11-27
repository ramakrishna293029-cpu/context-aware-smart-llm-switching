/**
 * @file chat.js
 * @description Calm Editorial Chat Timeline, Model-Shift Dividers, Route Recovery Banners,
 * Layer-1/2 Model Attribution, Feedback Loop, Retry Compare & Edit/Branch Support.
 */

import {
  $,
  _renderMathInElement,
  applyTierHue,
  buildHelpTipHtml,
  copyToClipboard,
  escapeHtml,
  formatLatency,
  formatMarkdown,
  formatMoney,
  formatStreamingMarkdown,
  formatTierBadge,
  humanizeError,
  normalizeTierKey,
  setupHelpTipDelegation,
  shortModelName,
  showToast,
  smoothScrollToBottom,
} from "./utils.js";
import { AppStore, emitAppEvent } from "./store.js";
import { submitFeedback } from "./api.js";

const STARTER_CARDS = [
  {
    kicker: "Tier 1 · Fast Routine",
    title: "Summarize a concept cleanly",
    desc: "Shows lightweight fast-path routing with minimal latency and cost.",
    prompt: "Explain semantic caching in 3 crisp bullet points with a real-world example.",
  },
  {
    kicker: "Tier 4 · Code & Debugging",
    title: "Write thread-safe Python",
    desc: "Automatically shifts up to the code specialist tier for implementation rigor.",
    prompt: "Write a thread-safe Python LRU cache with TTL expiration and brief complexity notes.",
  },
  {
    kicker: "Tier 5 · Deep Reasoning",
    title: "Prove a mathematical result",
    desc: "Routes deductive multi-step proofs to deep reasoning models.",
    prompt: "Prove that sqrt(2) is irrational and explain why the same structure extends to sqrt(3).",
  },
  {
    kicker: "Tier 3 · Architecture Tradeoffs",
    title: "Compare system designs",
    desc: "Balances cost and synthesis depth for engineering tradeoff questions.",
    prompt: "Compare relational Postgres vs document stores for write-heavy audit event logs.",
  },
];

let _callbacks = {
  onSelectStarter: null,
  onOpenSettings: null,
  onOpenInspector: null,
  onRetryPrompt: null,
  onEditBranch: null,
};

export function configureChatCallbacks(cbs = {}) {
  _callbacks = { ..._callbacks, ...cbs };
}

export function getTurnMeta(msg) {
  const m = msg?.meta ? { ...msg, ...msg.meta } : (msg || {});
  const modelId = m.selected_model || m.target_model || m.model?.model_id || (typeof m.model === "string" ? m.model : "") || "";
  const rawTier = m.tier || m.target_tier || m.model?.tier || modelId;
  const tierKey = rawTier ? normalizeTierKey(rawTier) : "";
  return {
    ...m,
    selected_model: modelId,
    tierKey,
    switch_reason: m.switch_reason || m.reason || "",
  };
}

function buildShiftDividerHtml(prevMeta, currMeta) {
  if (!prevMeta?.tierKey || !currMeta?.tierKey) return "";
  if (prevMeta.tierKey === currMeta.tierKey) return "";
  const prevT = formatTierBadge(prevMeta.tierKey);
  const currT = formatTierBadge(currMeta.tierKey);
  const reason = currMeta.escalation_reason || currMeta.switch_reason || currMeta.analyzer?.task_type || "Complexity shift";
  const reqIdAttr = currMeta.request_id ? ` data-inspect-id="${escapeHtml(currMeta.request_id)}"` : "";
  return `
    <div class="model-shift-divider" role="separator">
      <button type="button" class="model-shift-pill" data-action="inspect-shift"${reqIdAttr}>
        <strong>Switched from ${escapeHtml(prevT)} to ${escapeHtml(currT)}</strong>
        <span>${escapeHtml(String(reason).slice(0, 56))}</span>
      </button>
    </div>`;
}

function _cleanFallbackReason(rawReason) {
  if (!rawReason) return "Primary provider unavailable";
  let str = String(rawReason).trim();
  if (/429|quota|rate\s*limit|resource_exhausted/i.test(str)) {
    return "Primary provider rate-limited (429) · Fast failover activated";
  }
  if (/timeout|timed\s*out/i.test(str)) {
    return "Primary provider timed out · Resilient failover activated";
  }
  if (/401|403|unauthorized|forbidden|invalid.*key/i.test(str)) {
    return "Primary authentication failed · Failover activated";
  }
  str = str.replace(/https?:\/\/[^\s]+/g, "").replace(/^.*Error:\s*/i, "").trim();
  str = str.replace(/[:\s\-_]+$/, "");
  if (!str || str.length < 3) return "Primary provider unavailable · Backup active";
  return `${str} · Failover activated`;
}

function buildRecoveryBannerHtml(meta) {
  if (AppStore.allowAutoFallback === false) return "";
  const escalated = Boolean(meta.escalation_used || meta.escalated);
  const fallback = Boolean(meta.fallback_used);
  if (!escalated && !fallback) return "";

  const isEsc = escalated;
  const cls = isEsc ? "route-banner route-banner--escalated" : "route-banner route-banner--fallback";
  const fromT = meta.original_tier ? formatTierBadge(meta.original_tier) : null;
  const toT = formatTierBadge(meta.escalated_tier || meta.tierKey);
  const reasonText = isEsc
    ? (meta.escalation_reason || "higher confidence required")
    : _cleanFallbackReason(meta.fallback_reason);
  const title = isEsc
    ? `Automatically stepped up from ${fromT || "lower tier"} to ${toT}: ${reasonText}`
    : (fromT && fromT !== toT
        ? `Switched from ${fromT} to backup provider on ${toT} (${reasonText})`
        : `Switched to backup provider on ${toT} (${reasonText})`);

  const inspectBtn = meta.request_id
    ? `<button type="button" class="btn-ghost btn-sm" data-action="open-inspector" data-request-id="${escapeHtml(meta.request_id)}">Inspect trace</button>`
    : "";

  return `<div class="${cls}"><span>${escapeHtml(title)}</span>${inspectBtn}</div>`;
}

function buildWhyDrawerHtml(meta, isOpen = false) {
  const matchedTier = (AppStore.tiers || []).find((t) => t.tier_id === meta.tierKey || normalizeTierKey(t.tier_id) === meta.tierKey);
  const autoRole = meta.suggested_role || matchedTier?.suggested_role || null;
  const reason = meta.routing_rationale || matchedTier?.routing_rationale || meta.switch_reason || "Matched prompt complexity, task type, and active routing strategy.";
  const verifiedBenchmarks = meta.verified_benchmarks || matchedTier?.verified_benchmarks || null;
  const verifiedChips = verifiedBenchmarks && typeof verifiedBenchmarks === "object"
    ? Object.entries(verifiedBenchmarks).map(([k, v]) => `<span class="badge">${escapeHtml(k)}: ${Number(v).toFixed(1)}</span>`).join("")
    : "";

  const taskType = meta.analyzer?.task_type || meta.task_type || "general";
  const complexity = meta.analyzer?.complexity || meta.complexity || "medium";
  const conf = meta.bandit_score != null ? `UCB ${Number(meta.bandit_score).toFixed(3)}` : null;
  const cands = Array.isArray(meta.candidates) ? meta.candidates.slice(0, 8) : [];
  const candsChips = cands
    .map((c) => `<span class="badge">${escapeHtml(shortModelName(c.name || c.model_id))} · ${Number(c.total || 0).toFixed(2)}</span>`)
    .join("");

  const topicMs = meta.analyzer_latency_ms ?? meta.analyzer?.latency_ms ?? null;
  const selectionMs = meta.routing_latency_ms ?? null;
  const firstWordMs = meta.ttft_ms ?? null;
  const writingMs = meta.latency_ms ?? null;

  const scoreTip = typeof buildHelpTipHtml === "function"
    ? buildHelpTipHtml(
        "Routing score & exploration",
        "Scores combine predicted quality, latency, and cost with an exploration bonus (alpha * uncertainty) so less-tested models are evaluated fairly."
      )
    : "";
  const timingTip = typeof buildHelpTipHtml === "function"
    ? buildHelpTipHtml(
        "Stage timings",
        "Topic review classifies your prompt, Selection picks the tier, First word measures time-to-first-token, and Writing is generation duration."
      )
    : "";

  const traceBtn = meta.request_id
    ? `<button type="button" class="btn-secondary btn-sm" data-action="open-inspector" data-request-id="${escapeHtml(meta.request_id)}">Full routing trace</button>`
    : "";

  return `
    <div class="why-drawer${isOpen ? " open" : ""}">
      <div class="why-drawer-inner">
        <div class="why-card">
          <div class="why-card-header">
            <strong>Why ${escapeHtml(shortModelName(meta.selected_model || "this model"))}?</strong>
            <span class="badge">${escapeHtml(taskType)} · ${escapeHtml(complexity)}</span>
            ${autoRole ? `<span class="badge">${escapeHtml(autoRole)}</span>` : ""}
            ${meta.document_mode ? `<span class="badge">${meta.document_mode === "rag_chunks" ? "Doc Excerpts (RAG)" : "Full Document"}</span>` : ""}
          </div>
          <p class="why-card-reason">${escapeHtml(reason)}</p>
          ${verifiedChips ? `<div class="why-card-chips">${verifiedChips}</div>` : ""}
          <div class="why-stage-timings" aria-label="Routing stage timings">
            <div class="why-stage-chip">
              <span class="why-stage-label">Topic review</span>
              <span class="why-stage-val">${escapeHtml(formatLatency(topicMs))}</span>
            </div>
            <div class="why-stage-chip">
              <span class="why-stage-label">Selection</span>
              <span class="why-stage-val">${escapeHtml(formatLatency(selectionMs))}</span>
            </div>
            <div class="why-stage-chip">
              <span class="why-stage-label">First word</span>
              <span class="why-stage-val">${escapeHtml(formatLatency(firstWordMs))}</span>
            </div>
            <div class="why-stage-chip">
              <span class="why-stage-label">Writing</span>
              <span class="why-stage-val">${escapeHtml(formatLatency(writingMs))}</span>
            </div>
            ${timingTip}
          </div>
          <div class="why-card-chips">
            ${conf ? `<span class="badge">${escapeHtml(conf)}</span>` : ""}
            ${scoreTip}
            ${candsChips}
          </div>
          <div class="why-card-footer">
            <button type="button" class="btn-ghost btn-sm" data-action="goto-model" data-tier="${escapeHtml(meta.tierKey)}" data-model="${escapeHtml(meta.selected_model)}">View in Models catalog</button>
            ${traceBtn}
          </div>
        </div>
      </div>
    </div>`;
}

export function buildAssistantCardElement(msg, { msgIndex = -1, prevMeta = null, userPromptForTurn = "" } = {}) {
  const meta = getTurnMeta(msg);
  const wrap = document.createElement("div");
  wrap.className = "assistant-turn-wrap";
  if (msgIndex >= 0) wrap.dataset.msgIndex = String(msgIndex);

  const shiftHtml = buildShiftDividerHtml(prevMeta, meta);
  const recoveryHtml = buildRecoveryBannerHtml(meta);
  const tierShort = formatTierBadge(meta.tierKey);
  const origTierShort = meta.original_tier ? formatTierBadge(meta.original_tier) : null;
  const isFallback = Boolean(meta.fallback_used && origTierShort && origTierShort !== tierShort);
  const tierDisplay = isFallback ? `${origTierShort} to ${tierShort}` : tierShort;
  const fallbackBadge = isFallback
    ? `<span class="badge badge--warning badge--compact">Fallback</span>`
    : "";
  const modelShort = shortModelName(meta.selected_model);
  const latencyText = formatLatency(meta.total_latency_ms || meta.latency_ms);
  const costVal = meta.total_cost_usd ?? meta.estimated_cost_usd;
  const costText = costVal != null ? formatMoney(costVal) : "$0.00";
  const savingsPct = meta.savings_percent != null ? Number(meta.savings_percent) : null;
  const savingsHtml = savingsPct && savingsPct > 0
    ? `<span class="attribution-savings">Saved ${savingsPct.toFixed(0)}%</span>`
    : "";

  const reasoningText = meta.reasoning || msg.reasoning || "";
  const thoughtDurationMs = meta.reasoningMs ?? meta.reasoning_ms ?? msg.reasoningMs ?? null;
  const thoughtHeading = thoughtDurationMs && Number(thoughtDurationMs) > 0
    ? `Thought for ${(Number(thoughtDurationMs) / 1000).toFixed(1)}s · Read steps`
    : "Thought steps · Read steps";
  const thoughtHtml = reasoningText
    ? `<div class="thought-accordion">
         <button type="button" class="thought-toggle" data-action="toggle-thought" aria-expanded="false">
           <span>${escapeHtml(thoughtHeading)}</span>
           <span class="text-muted">Show</span>
         </button>
         <div class="thought-panel"><div class="thought-panel-inner"><div class="thought-body">${escapeHtml(reasoningText)}</div></div></div>
       </div>`
    : "";

  const cmp = msg.comparePrevious || msg.meta?.comparePrevious || null;
  let compareHtml = `<div class="msg-text-body">${formatMarkdown(msg.content)}</div>`;
  if (cmp) {
    const origTierKey = normalizeTierKey(cmp.tier || cmp.model);
    const origTier = formatTierBadge(origTierKey);
    const origModel = shortModelName(cmp.model);
    const origCostVal = Number(cmp.cost ?? 0);
    const currCostVal = Number(costVal ?? 0);
    const origCost = formatMoney(origCostVal);
    const origLat = formatLatency(cmp.latencyMs);
    const compareMode = msg.compareViewMode || "side";

    const costDelta = currCostVal - origCostVal;
    const costDiffStr = Math.abs(costDelta) < 1e-7
      ? "same cost"
      : `${costDelta > 0 ? "+" : "-"}${formatMoney(Math.abs(costDelta))}`;
    const currLatNum = Number(meta.total_latency_ms || meta.latency_ms || 0);
    const origLatNum = Number(cmp.latencyMs || 0);
    const latDiffStr = currLatNum > 0 && origLatNum > 0
      ? `${currLatNum >= origLatNum ? "+" : ""}${Math.round(currLatNum - origLatNum)} ms`
      : "";
    const tierDiffStr = origTier !== tierShort ? `${origTier} vs ${tierShort}` : `${tierShort} vs ${tierShort}`;
    const diffSummary = [tierDiffStr, costDiffStr, latDiffStr].filter(Boolean).join(" · ");

    compareHtml = `
      <div class="compare-section">
        <div class="compare-toggle-bar">
          <div class="compare-diff-summary">
            <strong>Compare</strong>
            <span>${escapeHtml(diffSummary)}</span>
          </div>
          <div class="compare-toggle-pills" role="group" aria-label="Compare response version">
            <button type="button" class="compare-mode-btn${compareMode === "original" ? " active" : ""}" data-action="set-compare-mode" data-compare-mode="original" aria-pressed="${compareMode === "original"}">Original</button>
            <button type="button" class="compare-mode-btn${compareMode === "retry" ? " active" : ""}" data-action="set-compare-mode" data-compare-mode="retry" aria-pressed="${compareMode === "retry"}">Retry</button>
            <button type="button" class="compare-mode-btn${compareMode === "side" ? " active" : ""}" data-action="set-compare-mode" data-compare-mode="side" aria-pressed="${compareMode === "side"}">Side-by-side</button>
          </div>
        </div>
        <div class="retry-compare-grid${compareMode !== "side" ? " is-single" : ""}" data-compare-view="${escapeHtml(compareMode)}">
          <div class="compare-pane${compareMode === "retry" ? " hidden" : ""}" data-compare-pane="original">
            <div class="compare-pane-head">
              <span>Original · ${escapeHtml(origTier)} ${escapeHtml(origModel)}</span>
              <span>${escapeHtml(origLat)} · ${escapeHtml(origCost)}</span>
            </div>
            <div class="msg-text-body">${formatMarkdown(cmp.content)}</div>
          </div>
          <div class="compare-pane compare-pane--active${compareMode === "original" ? " hidden" : ""}" data-compare-pane="retry">
            <div class="compare-pane-head">
              <span>Retry · ${escapeHtml(tierShort)} ${escapeHtml(modelShort)}</span>
              <span>${escapeHtml(latencyText)} · ${escapeHtml(costText)}</span>
            </div>
            <div class="msg-text-body">${formatMarkdown(msg.content)}</div>
          </div>
        </div>
      </div>`;
  }

  const reqIdAttr = meta.request_id ? `data-request-id="${escapeHtml(meta.request_id)}"` : "";
  const vote = msg.feedbackVote || null;

  wrap.innerHTML = `
    ${shiftHtml}
    <article class="assistant-turn">
      ${recoveryHtml}
      <div class="assistant-attribution">
        <div class="attribution-left">
          <button type="button" class="attribution-model-btn" data-action="goto-model" data-tier="${escapeHtml(meta.tierKey)}" data-model="${escapeHtml(meta.selected_model)}" title="Inspect model in Models catalog">
            <span class="tier-pill" data-tier="${escapeHtml(meta.tierKey)}">${escapeHtml(tierDisplay)}</span>
            <span>${escapeHtml(modelShort)}</span>
          </button>
          ${fallbackBadge}
          <span class="attribution-meta">${escapeHtml(latencyText)} &middot; ${escapeHtml(costText)}</span>
          ${savingsHtml}
        </div>
        <button type="button" class="msg-action-btn" data-action="toggle-why" aria-expanded="false">Why this model?</button>
      </div>

      ${buildWhyDrawerHtml(meta, false)}
      ${thoughtHtml}
      ${compareHtml}

      <div class="turn-actions">
        <div class="turn-actions-group">
          <button type="button" class="msg-action-btn" data-action="copy-answer">Copy</button>
          <button type="button" class="msg-action-btn${vote === 1 ? " active-ok" : ""}" data-action="feedback-up" ${reqIdAttr}>Helpful</button>
          <button type="button" class="msg-action-btn${vote === -1 ? " active" : ""}" data-action="feedback-down" ${reqIdAttr}>Not quite</button>
          <button type="button" class="msg-action-btn" data-action="toggle-retry-menu">Retry &amp; Compare</button>
        </div>
        ${meta.request_id ? `<button type="button" class="msg-action-btn" data-action="open-inspector" ${reqIdAttr}>Decision trace</button>` : ""}
      </div>

      <div class="retry-preset-bar hidden" data-prompt="${escapeHtml(userPromptForTurn)}">
        <span>Retry using:</span>
        <button type="button" class="btn-secondary btn-sm" data-retry-strategy="highest_quality">Best Quality (Higher Tier)</button>
        <button type="button" class="btn-secondary btn-sm" data-retry-strategy="fastest">Fastest</button>
        <button type="button" class="btn-secondary btn-sm" data-retry-strategy="lowest_cost">Lowest Cost</button>
        <button type="button" class="btn-secondary btn-sm" data-retry-strategy="balanced">Balanced</button>
      </div>
    </article>`;

  wrap.querySelectorAll(".msg-text-body").forEach((el) => _renderMathInElement(el));
  wrap.querySelectorAll(".tier-pill").forEach((el) => {
    const tKey = el.getAttribute("data-tier");
    if (tKey) applyTierHue(el, tKey);
  });
  return wrap;
}

export function appendUserMessageToUI(text, msgIndex = -1, attachments = []) {
  const list = $("chat-messages");
  if (!list) return null;
  list.querySelector("#welcome-hero")?.remove();

  const docs = Array.isArray(attachments) ? attachments : [];
  const attHtml = docs.length
    ? `<div class="msg-attachments-row">${docs.map((d) => {
        const ext = escapeHtml((d.extension || ".txt").replace(/^\./, "").toUpperCase());
        const name = escapeHtml(d.filename || "file");
        const tok = d.token_count ? ` · ${Number(d.token_count).toLocaleString()} tok` : "";
        return `<span class="msg-attachment-badge">[${ext}] ${name}${escapeHtml(tok)}</span>`;
      }).join("")}</div>`
    : "";

  const row = document.createElement("div");
  row.className = "msg-row msg-row--user";
  if (msgIndex >= 0) row.dataset.msgIndex = String(msgIndex);
  row.innerHTML = `
    <div class="user-bubble-wrap">
      ${attHtml}
      <div class="user-bubble">${escapeHtml(text)}</div>
      <div class="user-msg-actions">
        <button type="button" class="msg-action-btn" data-action="edit-branch" data-msg-index="${msgIndex}">Edit &amp; branch</button>
      </div>
    </div>`;
  list.appendChild(row);
  smoothScrollToBottom($("chat-container"), AppStore.isUserScrolledUp);
  return row;
}

export function appendErrorRecoveryCard(err, onRetry = null, onRetryFastest = null) {
  const list = $("chat-messages");
  if (!list) return;
  const info = humanizeError(err);
  const rawTrace = info.rawDetail || err?.stack || err?.message || String(err || "Unknown error");
  const isRateOrTimeout = Boolean(
    info.secondaryAction === "fastest" ||
    info.action === "retry" ||
    err?.status === 429 ||
    err?.status === 503 ||
    /429|rate|limit|quota|timeout|503/i.test(String(err?.message || ""))
  );
  const settingsLabel = info.action === "settings" ? (info.actionLabel || "Check API key") : "Check API key";

  const card = document.createElement("div");
  card.className = "error-recovery-card";
  card.innerHTML = `
    <div class="error-recovery-title">${escapeHtml(info.title)}</div>
    <div class="error-recovery-desc">${escapeHtml(info.detail)}</div>
    <div class="error-recovery-actions">
      ${info.action === "settings" ? `<button type="button" class="btn-primary btn-sm" data-action="err-open-settings">${escapeHtml(settingsLabel)}</button>` : ""}
      ${info.action === "limits" ? `<button type="button" class="btn-secondary btn-sm" data-action="err-open-limits">${escapeHtml(info.actionLabel || "Adjust Limits")}</button>` : ""}
      ${onRetry && info.action === "retry" ? `<button type="button" class="btn-primary btn-sm" data-action="err-retry">${escapeHtml(info.actionLabel || "Retry Request")}</button>` : ""}
      ${onRetryFastest && isRateOrTimeout ? `<button type="button" class="btn-secondary btn-sm" data-action="err-retry-fastest">${escapeHtml(info.secondaryActionLabel || "Retry with fastest")}</button>` : ""}
    </div>
    <details class="error-recovery-details">
      <summary>Technical details</summary>
      <pre class="error-recovery-raw">${escapeHtml(rawTrace)}</pre>
    </details>`;
  card.querySelector('[data-action="err-open-settings"]')?.addEventListener("click", (e) => _callbacks.onOpenSettings?.(e.currentTarget));
  card.querySelector('[data-action="err-open-limits"]')?.addEventListener("click", () => {
    $("limits-popover")?.classList.remove("hidden");
    $("limits-popover-btn")?.setAttribute("aria-expanded", "true");
  });
  card.querySelector('[data-action="err-retry"]')?.addEventListener("click", () => {
    card.remove();
    onRetry?.();
  });
  card.querySelector('[data-action="err-retry-fastest"]')?.addEventListener("click", () => {
    card.remove();
    onRetryFastest?.();
  });
  list.appendChild(card);
  smoothScrollToBottom($("chat-container"), false);
}

export function createStreamingPlaceholder(prevMeta = null, { replaceEl = null } = {}) {
  const list = $("chat-messages");
  if (!list) return null;
  list.querySelector("#welcome-hero")?.remove();

  const container = document.createElement("div");
  container.className = "assistant-turn-wrap is-streaming-wrap";
  container.innerHTML = `
    <div class="stream-shift-slot"></div>
    <article class="assistant-turn">
      <div class="assistant-attribution">
        <div class="attribution-left">
          <span class="badge" data-stream-badge>Selecting tier...</span>
          <span class="attribution-meta" data-stream-meta>Analyzing prompt</span>
        </div>
      </div>
      <div class="thought-accordion hidden" data-stream-thought>
        <button type="button" class="thought-toggle" data-action="toggle-thought" aria-expanded="true">
          <span data-stream-thought-label>Thought for 0.0s · Read steps</span>
          <span class="text-muted">Hide</span>
        </button>
        <div class="thought-panel"><div class="thought-panel-inner"><div class="thought-body" data-stream-thought-body></div></div></div>
      </div>
      <div class="msg-text-body" data-stream-body><span class="streaming-cursor"></span></div>
    </article>`;

  if (replaceEl && replaceEl.parentElement) {
    replaceEl.replaceWith(container);
  } else {
    list.appendChild(container);
  }
  smoothScrollToBottom($("chat-container"), AppStore.isUserScrolledUp);

  let rawAnswer = "";
  let rawReasoning = "";
  let routingMeta = null;
  let reasoningStartMs = null;
  let reasoningElapsedMs = 0;
  let thoughtCollapsedOnAnswer = false;
  let rafId = null;
  let timerId = null;
  let isRenderPending = false;
  let lastRenderTime = 0;
  const STREAM_RENDER_INTERVAL_MS = 40; // Throttle to ~25fps during token deluge

  return {
    element: container,
    setAnalyzer(info) {
      const metaEl = container.querySelector("[data-stream-meta]");
      if (metaEl && info) {
        metaEl.textContent = `Detected ${info.task_type || "general"} · ${info.complexity || "medium"}`;
      }
    },
    setRouting(data) {
      routingMeta = data;
      const badgeEl = container.querySelector("[data-stream-badge]");
      const metaEl = container.querySelector("[data-stream-meta]");
      const shiftSlot = container.querySelector(".stream-shift-slot");
      const tierKey = normalizeTierKey(data.tier || data.target_tier || data.selected_model);
      if (badgeEl) {
        badgeEl.className = "tier-pill";
        badgeEl.dataset.tier = tierKey;
        badgeEl.textContent = `${formatTierBadge(tierKey)} · ${shortModelName(data.selected_model || data.model)}`;
      }
      if (metaEl) metaEl.textContent = "Streaming response...";
      if (shiftSlot && prevMeta) {
        shiftSlot.innerHTML = buildShiftDividerHtml(prevMeta, { ...data, tierKey });
      }
    },
    appendReasoning(delta) {
      rawReasoning += delta;
      if (reasoningStartMs === null) reasoningStartMs = performance.now();
      reasoningElapsedMs = performance.now() - reasoningStartMs;
      const acc = container.querySelector("[data-stream-thought]");
      const body = container.querySelector("[data-stream-thought-body]");
      const label = container.querySelector("[data-stream-thought-label]");
      if (acc) {
        acc.classList.remove("hidden");
        if (!thoughtCollapsedOnAnswer) {
          acc.classList.add("open");
          acc.querySelector(".thought-toggle")?.setAttribute("aria-expanded", "true");
        }
      }
      if (label) {
        label.textContent = `Thought for ${(reasoningElapsedMs / 1000).toFixed(1)}s · Read steps`;
      }
      if (body) body.textContent = rawReasoning;
      smoothScrollToBottom($("chat-container"), AppStore.isUserScrolledUp);
    },
    appendAnswer(delta) {
      rawAnswer += delta;
      if (!thoughtCollapsedOnAnswer) {
        thoughtCollapsedOnAnswer = true;
        if (reasoningStartMs !== null) {
          reasoningElapsedMs = performance.now() - reasoningStartMs;
        }
        const acc = container.querySelector("[data-stream-thought]");
        if (acc && !acc.classList.contains("hidden")) {
          acc.classList.remove("open");
          const btn = acc.querySelector(".thought-toggle");
          if (btn) {
            btn.setAttribute("aria-expanded", "false");
            const label = btn.querySelector("[data-stream-thought-label]");
            const hint = btn.querySelector("span.text-muted");
            if (label) label.textContent = `Thought for ${(reasoningElapsedMs / 1000).toFixed(1)}s · Read steps`;
            if (hint) hint.textContent = "Show";
          }
        }
      }

      // Throttled RAF batching for buttery smooth 60fps streaming without layout thrashing
      const performRender = () => {
        isRenderPending = false;
        rafId = null;
        timerId = null;
        lastRenderTime = performance.now();
        const body = container.querySelector("[data-stream-body]");
        if (body) {
          body.innerHTML = `${formatStreamingMarkdown(rawAnswer)}<span class="streaming-cursor"></span>`;
        }
        smoothScrollToBottom($("chat-container"), AppStore.isUserScrolledUp);
      };

      if (!isRenderPending) {
        const now = performance.now();
        const elapsed = now - lastRenderTime;
        isRenderPending = true;
        if (elapsed >= STREAM_RENDER_INTERVAL_MS) {
          rafId = requestAnimationFrame(performRender);
        } else {
          timerId = setTimeout(() => {
            rafId = requestAnimationFrame(performRender);
          }, STREAM_RENDER_INTERVAL_MS - elapsed);
        }
      }
    },
    getAccumulated() {
      return {
        answer: rawAnswer,
        reasoning: rawReasoning,
        reasoningMs: Math.round(reasoningElapsedMs),
        routingMeta,
      };
    },
    finalize(finalMsg, opts = {}) {
      if (rafId) cancelAnimationFrame(rafId);
      if (timerId) clearTimeout(timerId);
      const card = buildAssistantCardElement(finalMsg, opts);
      container.replaceWith(card);
      smoothScrollToBottom($("chat-container"), AppStore.isUserScrolledUp);
      return card;
    },
    destroy(restoreEl = null) {
      if (rafId) cancelAnimationFrame(rafId);
      if (timerId) clearTimeout(timerId);
      if (restoreEl) container.replaceWith(restoreEl);
      else container.remove();
    },
  };
}

function buildDemoBannerHtml() {
  const showBanner = (!AppStore.engineOnline || AppStore.isDemoMode) && !AppStore.demoBannerDismissed;
  if (!showBanner) return "";
  const msg = !AppStore.engineOnline
    ? "Router offline — check backend connection or add provider keys in Settings."
    : "Demo mode active — add a Gemini, Groq, OpenAI, or OpenRouter key in Settings to run live prompts.";
  return `
    <div class="demo-mode-banner">
      <span>${escapeHtml(msg)}</span>
      <div class="demo-mode-banner-actions">
        <button type="button" class="btn-secondary btn-sm" id="welcome-open-settings-btn">Provider Keys</button>
        <button type="button" class="demo-banner-dismiss-btn" id="dismiss-demo-banner-btn" title="Dismiss" aria-label="Dismiss demo mode notice">
          <svg width="14" height="14" aria-hidden="true"><use href="#i-close" /></svg>
        </button>
      </div>
    </div>`;
}

export function refreshWelcomeDemoBanner() {
  const hero = $("welcome-hero");
  if (!hero) return;
  const existing = hero.querySelector(".demo-mode-banner");
  const nextHtml = buildDemoBannerHtml();
  if (!nextHtml) {
    existing?.remove();
    return;
  }
  const tpl = document.createElement("div");
  tpl.innerHTML = nextHtml.trim();
  const nextBanner = tpl.firstElementChild;
  if (existing && nextBanner) existing.replaceWith(nextBanner);
  else if (nextBanner) hero.prepend(nextBanner);
}

export function getDynamicStarterCards() {
  const tiers = AppStore.tiers || [];
  if (tiers.length) {
    return tiers.slice(0, 4).map((t, idx) => {
      const tierId = t.tier_id || `tier_${t.tier_order || idx + 1}`;
      const badge = formatTierBadge(tierId);
      const role = t.suggested_role || "General Task Specialist";
      const model = shortModelName(t.endpoint_model);
      const fallbackCard = STARTER_CARDS[idx % STARTER_CARDS.length] || STARTER_CARDS[0];
      return {
        kicker: `${badge} · ${role}`,
        title: `Test ${model} directly`,
        desc: t.routing_rationale || fallbackCard.desc,
        prompt: fallbackCard.prompt,
      };
    });
  }
  return STARTER_CARDS;
}

function renderWelcomeHero(list) {
  const hero = document.createElement("div");
  hero.id = "welcome-hero";
  hero.className = "welcome-hero";

  const starters = getDynamicStarterCards();

  hero.innerHTML = `
    ${buildDemoBannerHtml()}
    <div>
      <h1 class="welcome-heading">Right model for every prompt, automatically.</h1>
      <p class="welcome-lead">Write naturally. Watch when conversations shift between fast routine models, coding specialists, and frontier reasoning.</p>
    </div>
    <div class="welcome-starters-grid">
      ${starters.map((c) => `
        <button type="button" class="welcome-prompt-card" data-prompt="${escapeHtml(c.prompt)}">
          <span class="welcome-prompt-kicker">${escapeHtml(c.kicker)}</span>
          <span class="welcome-prompt-title">${escapeHtml(c.title)}</span>
          <span class="welcome-prompt-desc">${escapeHtml(c.desc)}</span>
        </button>
      `).join("")}
    </div>`;

  list.appendChild(hero);
}

export function renderActiveSessionMessages(session) {
  const list = $("chat-messages");
  if (!list) return;
  list.innerHTML = "";

  const msgs = Array.isArray(session?.messages) ? session.messages : [];
  if (!msgs.length) {
    renderWelcomeHero(list);
    return;
  }

  let prevAssistantMeta = null;
  let lastUserPrompt = "";

  msgs.forEach((msg, idx) => {
    if (msg.role === "user") {
      lastUserPrompt = msg.content || "";
      appendUserMessageToUI(msg.content || "", idx, msg.meta?.attachments || []);
    } else if (msg.role === "assistant") {
      const card = buildAssistantCardElement(msg, {
        msgIndex: idx,
        prevMeta: prevAssistantMeta,
        userPromptForTurn: lastUserPrompt,
      });
      list.appendChild(card);
      prevAssistantMeta = getTurnMeta(msg);
    }
  });

  const scrollBox = $("chat-container");
  if (scrollBox) {
    scrollBox.scrollTop = scrollBox.scrollHeight;
    AppStore.isUserScrolledUp = false;
    $("jump-latest-btn")?.classList.add("hidden");
  }
}

let _chatEventsBound = false;
export function setupChatInteractions(sessionManager) {
  if (_chatEventsBound || typeof document === "undefined") return;
  _chatEventsBound = true;

  const list = $("chat-messages");
  const scrollBox = $("chat-container");
  const jumpBtn = $("jump-latest-btn");

  if (scrollBox && jumpBtn) {
    scrollBox.addEventListener("scroll", () => {
      const distFromBottom = scrollBox.scrollHeight - scrollBox.scrollTop - scrollBox.clientHeight;
      const scrolledUp = distFromBottom > 120;
      AppStore.isUserScrolledUp = scrolledUp;
      jumpBtn.classList.toggle("hidden", !scrolledUp);
    });
    jumpBtn.addEventListener("click", () => {
      AppStore.isUserScrolledUp = false;
      smoothScrollToBottom(scrollBox, false);
      jumpBtn.classList.add("hidden");
    });
  }

  if (!list) return;
  if (typeof setupHelpTipDelegation === "function") {
    setupHelpTipDelegation(list);
  }

  list.addEventListener("click", async (e) => {
    const starter = e.target.closest(".welcome-prompt-card");
    if (starter) {
      const prompt = starter.getAttribute("data-prompt");
      if (prompt) _callbacks.onSelectStarter?.(prompt);
      return;
    }

    if (e.target.closest("#welcome-open-settings-btn")) {
      _callbacks.onOpenSettings?.(e.target);
      return;
    }

    if (e.target.closest("#dismiss-demo-banner-btn")) {
      AppStore.demoBannerDismissed = true;
      e.target.closest(".demo-mode-banner")?.remove();
      return;
    }

    const retryPreset = e.target.closest("[data-retry-strategy]");
    if (retryPreset) {
      const bar = retryPreset.closest(".retry-preset-bar");
      const wrap = retryPreset.closest(".assistant-turn-wrap");
      const msgIdx = Number(wrap?.dataset.msgIndex ?? -1);
      const strategy = retryPreset.getAttribute("data-retry-strategy");
      const prompt = bar?.getAttribute("data-prompt");
      bar?.classList.add("hidden");
      if (prompt) {
        const active = sessionManager?.getActive();
        const prevMsg = active?.messages?.[msgIdx] || null;
        _callbacks.onRetryPrompt?.(prompt, strategy, prevMsg, msgIdx);
      }
      return;
    }

    const actionEl = e.target.closest("[data-action]");
    if (!actionEl) return;
    const action = actionEl.getAttribute("data-action");

    if (action === "toggle-thought") {
      const acc = actionEl.closest(".thought-accordion");
      if (!acc) return;
      const open = acc.classList.toggle("open");
      actionEl.setAttribute("aria-expanded", String(open));
      const label = actionEl.querySelector("span.text-muted");
      if (label) label.textContent = open ? "Hide" : "Show";
      return;
    }

    if (action === "toggle-why") {
      const turn = actionEl.closest(".assistant-turn");
      const drawer = turn?.querySelector(".why-drawer");
      if (!drawer) return;
      const open = drawer.classList.toggle("open");
      actionEl.setAttribute("aria-expanded", String(open));
      return;
    }

    if (action === "goto-model") {
      const tier = actionEl.getAttribute("data-tier");
      const model = actionEl.getAttribute("data-model");
      emitAppEvent("navigate:registry", { tier, model });
      return;
    }

    if (action === "open-inspector" || action === "inspect-shift") {
      const reqId = actionEl.getAttribute("data-request-id") || actionEl.getAttribute("data-inspect-id");
      if (reqId) _callbacks.onOpenInspector?.(reqId, actionEl);
      else actionEl.closest(".assistant-turn")?.querySelector('[data-action="toggle-why"]')?.click();
      return;
    }

    if (action === "toggle-retry-menu") {
      actionEl.closest(".assistant-turn")?.querySelector(".retry-preset-bar")?.classList.toggle("hidden");
      return;
    }

    if (action === "set-compare-mode") {
      const mode = actionEl.getAttribute("data-compare-mode") || "side";
      const wrap = actionEl.closest(".assistant-turn-wrap");
      const grid = wrap?.querySelector(".retry-compare-grid");
      if (grid) {
        grid.dataset.compareView = mode;
        grid.classList.toggle("is-single", mode !== "side");
        grid.querySelector('[data-compare-pane="original"]')?.classList.toggle("hidden", mode === "retry");
        grid.querySelector('[data-compare-pane="retry"]')?.classList.toggle("hidden", mode === "original");
      }
      wrap?.querySelectorAll(".compare-mode-btn").forEach((b) => {
        const active = b.getAttribute("data-compare-mode") === mode;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      const idx = Number(wrap?.dataset.msgIndex ?? -1);
      const activeSess = sessionManager?.getActive();
      if (activeSess?.messages?.[idx]) {
        activeSess.messages[idx].compareViewMode = mode;
        sessionManager.save();
      }
      return;
    }

    if (action === "copy-answer") {
      const wrap = actionEl.closest(".assistant-turn-wrap");
      const idx = Number(wrap?.dataset.msgIndex ?? -1);
      const raw = sessionManager?.getActive()?.messages?.[idx]?.content
        || wrap?.querySelector(".msg-text-body")?.innerText || "";
      if (raw && await copyToClipboard(raw)) {
        showToast("Response copied", "success");
      }
      return;
    }

    if (action === "feedback-up" || action === "feedback-down") {
      const reqId = actionEl.getAttribute("data-request-id");
      const reward = action === "feedback-up" ? 1.0 : -1.0;
      const wrap = actionEl.closest(".assistant-turn-wrap");
      const idx = Number(wrap?.dataset.msgIndex ?? -1);
      const active = sessionManager?.getActive();
      if (active?.messages?.[idx]) {
        active.messages[idx].feedbackVote = reward;
        sessionManager.save();
      }
      const group = actionEl.parentElement;
      group?.querySelector('[data-action="feedback-up"]')?.classList.toggle("active-ok", reward > 0);
      group?.querySelector('[data-action="feedback-down"]')?.classList.toggle("active", reward < 0);

      if (reqId) {
        try {
          await submitFeedback({ request_id: Number(reqId), rating: reward });
          showToast(reward > 0 ? "Feedback saved — reinforces this tier" : "Noted — future similar prompts adjust score", "success");
        } catch (err) {
          showToast("Saved feedback locally", "info");
        }
      } else {
        showToast("Feedback recorded", "info");
      }
      return;
    }

    if (action === "edit-branch") {
      const idx = Number(actionEl.getAttribute("data-msg-index") ?? -1);
      const row = actionEl.closest(".msg-row--user");
      const active = sessionManager?.getActive();
      const origText = active?.messages?.[idx]?.content || row?.querySelector(".user-bubble")?.textContent || "";
      if (!row || row.querySelector(".branch-editor")) return;

      const editor = document.createElement("div");
      editor.className = "branch-editor";
      editor.innerHTML = `
        <textarea aria-label="Edit prompt to branch conversation">${escapeHtml(origText)}</textarea>
        <div class="branch-editor-actions">
          <button type="button" class="btn-ghost btn-sm" data-branch-cancel>Cancel</button>
          <button type="button" class="btn-primary btn-sm" data-branch-send>Save &amp; Branch</button>
        </div>`;
      row.appendChild(editor);
      const ta = editor.querySelector("textarea");
      ta?.focus();
      editor.querySelector("[data-branch-cancel]")?.addEventListener("click", () => editor.remove());
      editor.querySelector("[data-branch-send]")?.addEventListener("click", () => {
        const nextText = (ta?.value || "").trim();
        editor.remove();
        if (nextText) _callbacks.onEditBranch?.(idx, nextText);
      });
    }
  });
}
