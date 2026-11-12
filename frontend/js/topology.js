/**
 * @file topology.js
 * @description Quiet Routing Status Strip & Expandable 6-Tier Drawer.
 * Hydrates dynamically from `AppStore.models` and emits cross-page navigation
 * events to inspect tiers in the Models catalog.
 */

import { $, $$, escapeHtml, formatTierBadge, formatTierName, normalizeTierKey, shortModelName } from "./utils.js";
import { AppStore, emitAppEvent, subscribeStore } from "./store.js";

const DEFAULT_TIER_SUMMARY = {
  tier_1: { model: "gemini-3.5-flash-lite", priceIn: 0.075, latency: 300, role: "Fast Routine" },
  tier_2: { model: "openai/gpt-oss-20b", priceIn: 0.075, latency: 200, role: "Fast General" },
  tier_3: { model: "gemini-3.6-flash", priceIn: 0.15, latency: 450, role: "Balanced" },
  tier_4: { model: "qwen/qwen3.8-27b", priceIn: 0.8, latency: 320, role: "Code & Tech" },
  tier_5: { model: "openai/gpt-oss-120b", priceIn: 0.15, latency: 480, role: "Deep Reasoning" },
  tier_6: { model: "gemini-3.8-flash", priceIn: 0.3, latency: 600, role: "Frontier" },
};

const STRATEGY_DISPLAY = {
  balanced: "Balanced",
  lowest_cost: "Lowest Cost",
  fastest: "Fastest",
  highest_quality: "Best Quality",
};

function formatQuietStatus() {
  const strat = STRATEGY_DISPLAY[AppStore.strategy || "balanced"] || "Balanced";
  const count = (Array.isArray(AppStore.models)
    ? AppStore.models.filter((m) => m.tier && m.tier !== "analyzer").length
    : 0) || 6;
  return `Auto · ${strat} · ${count} ready`;
}

export function formatTierDisplay(tier) {
  const norm = normalizeTierKey(tier);
  const spec = getTierSpec(norm);
  return `${formatTierName(norm)}: ${spec.model} (${spec.role})`;
}

function getTierSpec(normTier) {
  const list = Array.isArray(AppStore.models) ? AppStore.models : [];
  const found = list.find((m) => normalizeTierKey(m.tier) === normTier);
  const fallback = DEFAULT_TIER_SUMMARY[normTier] || DEFAULT_TIER_SUMMARY.tier_1;
  if (found) {
    return {
      model: shortModelName(found.endpoint_model || found.name || found.id || found.model_id),
      priceIn: Number(found.input_price_per_1m ?? found.input_price_per_mtok ?? found.input_cost_per_1m ?? fallback.priceIn),
      latency: Math.round(Number(found.avg_latency_ms ?? found.expected_latency_ms ?? found.latency_ms ?? fallback.latency)),
      role: found.role || fallback.role || "Tier",
    };
  }
  return fallback;
}

export function renderDrawerSpecs(activeTierKey = null) {
  for (let i = 1; i <= 6; i++) {
    const tierKey = `tier_${i}`;
    const card = $(`dnode-${tierKey}`);
    if (!card) continue;
    const spec = getTierSpec(tierKey);
    const isSel = activeTierKey && normalizeTierKey(activeTierKey) === tierKey;
    card.classList.toggle("is-selected", Boolean(isSel));
    card.innerHTML = `
      <div class="drawer-tier-top">
        <span class="tier-pill" data-tier="${tierKey}">T${i}</span>
        <span class="text-muted">${escapeHtml(spec.role)}</span>
      </div>
      <div class="drawer-tier-model">${escapeHtml(spec.model)}</div>
      <div class="drawer-tier-stats">$${spec.priceIn.toFixed(3)}/1M &middot; ${spec.latency} ms</div>
    `;
  }
}

function clearTierStates() {
  $$(".pnode").forEach((el) => {
    el.classList.remove("is-active", "is-selected", "is-escalated");
  });
}

export function resetPipelineRibbon() {
  clearTierStates();
  const dot = $("pipeline-status-dot");
  if (dot) dot.className = "pipeline-status-dot";
  const msg = $("pipeline-status-msg");
  if (msg) msg.textContent = formatQuietStatus();
  const anState = $("pnode-analyzer-state");
  if (anState) anState.textContent = "Ready";
  const escPill = $("pipeline-escalation-pill");
  if (escPill) escPill.classList.add("hidden");
  renderDrawerSpecs(null);
}

export function updatePipelineToAnalyzing(queryPreview = "") {
  clearTierStates();
  const dot = $("pipeline-status-dot");
  if (dot) dot.className = "pipeline-status-dot analyzing";
  const msg = $("pipeline-status-msg");
  if (msg) {
    const snippet = queryPreview ? ` for "${queryPreview.slice(0, 42)}${queryPreview.length > 42 ? "..." : ""}"` : "";
    msg.textContent = `Analyzing complexity and selecting tier${snippet}`;
  }
  const anNode = $("pnode-analyzer");
  const anState = $("pnode-analyzer-state");
  if (anNode) anNode.classList.add("is-active");
  if (anState) anState.textContent = "Scoring";
  const escPill = $("pipeline-escalation-pill");
  if (escPill) escPill.classList.add("hidden");
}

export function updatePipelineAnalyzerResult(info) {
  const anState = $("pnode-analyzer-state");
  const anNode = $("pnode-analyzer");
  if (anNode) anNode.classList.remove("is-active");
  if (anState && info) {
    const task = info.task_type || info.task || "general";
    const c = info.complexity || "medium";
    anState.textContent = `${task} · ${c}`;
  }
  const msg = $("pipeline-status-msg");
  if (msg && info) {
    msg.textContent = `Detected ${info.task_type || "general"} (${info.complexity || "medium"}) — ranking 6 tiers`;
  }
}

export function updatePipelineRouting(data) {
  clearTierStates();
  const tierKey = normalizeTierKey(data?.tier || data?.target_tier || data?.selected_model);
  const dot = $("pipeline-status-dot");
  if (dot) dot.className = "pipeline-status-dot routing";

  const node = $(`pnode-${tierKey}`);
  if (node) node.classList.add("is-active");

  const msg = $("pipeline-status-msg");
  if (msg) {
    const modelName = shortModelName(data?.selected_model || data?.model);
    msg.textContent = `Streaming on ${formatTierBadge(tierKey)} (${modelName})`;
  }
  renderDrawerSpecs(tierKey);
}

export function updatePipelineDone(data) {
  clearTierStates();
  const tierKey = normalizeTierKey(data?.tier || data?.target_tier || data?.selected_model);
  const dot = $("pipeline-status-dot");
  if (dot) dot.className = "pipeline-status-dot done";

  const escalated = Boolean(data?.escalated || data?.escalation_used);
  const node = $(`pnode-${tierKey}`);
  if (node) {
    node.classList.add(escalated ? "is-escalated" : "is-selected");
  }

  const allowBanners = AppStore.allowAutoFallback !== false;
  const escPill = $("pipeline-escalation-pill");
  const escText = $("pipeline-escalation-text");
  if (escPill && escText) {
    if (!allowBanners) {
      escPill.classList.add("hidden");
    } else if (escalated) {
      escPill.classList.remove("hidden");
      const fromT = data?.original_tier ? formatTierBadge(data.original_tier) : "lower tier";
      escText.textContent = `Stepped up from ${fromT} to ${formatTierBadge(tierKey)}`;
    } else if (data?.fallback_used) {
      escPill.classList.remove("hidden");
      escText.textContent = "Backup fallback used";
    } else {
      escPill.classList.add("hidden");
    }
  }

  const msg = $("pipeline-status-msg");
  if (msg) {
    const modelName = shortModelName(data?.selected_model || data?.model);
    const ms = data?.total_latency_ms || data?.latency_ms;
    msg.textContent = `Served on ${formatTierBadge(tierKey)} (${modelName})${ms ? ` in ${Math.round(ms)} ms` : ""}`;
  }
  renderDrawerSpecs(tierKey);
}

let _wired = false;
export function setupRibbonToggle() {
  if (_wired || typeof document === "undefined") return;
  _wired = true;

  const btn = $("ribbon-toggle-btn");
  const drawer = $("ribbon-drawer");
  if (btn && drawer) {
    btn.addEventListener("click", () => {
      const open = drawer.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
      drawer.setAttribute("aria-hidden", String(!open));
      if (open) renderDrawerSpecs(null);
    });
  }

  document.addEventListener("click", (e) => {
    const tierBtn = e.target.closest(".pnode-clickable[data-tier], .drawer-tier-spec[data-tier]");
    if (!tierBtn) return;
    const tier = tierBtn.getAttribute("data-tier");
    if (tier) {
      emitAppEvent("navigate:registry", { tier });
    }
  });

  subscribeStore("models", () => {
    renderDrawerSpecs(null);
    if (!AppStore.isStreaming) {
      const msg = $("pipeline-status-msg");
      if (msg) msg.textContent = formatQuietStatus();
    }
  });
  subscribeStore("strategy", () => {
    if (!AppStore.isStreaming) {
      const msg = $("pipeline-status-msg");
      if (msg) msg.textContent = formatQuietStatus();
    }
  });
  subscribeStore("allowAutoFallback", ({ value }) => {
    if (value === false) {
      $("pipeline-escalation-pill")?.classList.add("hidden");
    }
  });
  renderDrawerSpecs(null);
}
