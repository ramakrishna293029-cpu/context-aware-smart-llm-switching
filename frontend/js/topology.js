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
  const count = (Array.isArray(AppStore.tiers) && AppStore.tiers.length > 0)
    ? AppStore.tiers.length
    : (Array.isArray(AppStore.models)
      ? AppStore.models.filter((m) => m.tier && m.tier !== "analyzer").length
      : 0) || 6;
  return `Auto · ${strat} · ${count} ready`;
}

export function formatTierDisplay(tier) {
  const norm = normalizeTierKey(tier);
  const spec = getTierSpec(norm);
  return `${formatTierName(norm)}: ${spec.model} (${spec.role})`;
}

export function getActiveTiersList() {
  if (Array.isArray(AppStore.tiers) && AppStore.tiers.length > 0) {
    return AppStore.tiers.map((t, idx) => {
      const tierId = t.tier_id || `tier_${idx + 1}`;
      const numMatch = String(tierId).match(/(?:tier[_\s-]*|t)?(\d+)/i);
      const tierNum = numMatch ? parseInt(numMatch[1], 10) : idx + 1;
      return {
        tierKey: tierId,
        tierNum,
        badge: `T${tierNum}`,
        name: t.display_label || `Tier ${tierNum}`,
        endpoint_model: t.endpoint_model || t.model_id || "default",
        role: t.display_label || t.specialty_focus || `Tier ${tierNum}`,
      };
    });
  }
  return Object.keys(DEFAULT_TIER_SUMMARY).map((k, idx) => ({
    tierKey: k,
    tierNum: idx + 1,
    badge: `T${idx + 1}`,
    name: `Tier ${idx + 1}`,
    endpoint_model: DEFAULT_TIER_SUMMARY[k].model,
    role: DEFAULT_TIER_SUMMARY[k].role,
  }));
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
  const storeTier = Array.isArray(AppStore.tiers)
    ? AppStore.tiers.find((t) => normalizeTierKey(t.tier_id) === normTier)
    : null;
  if (storeTier) {
    return {
      model: shortModelName(storeTier.endpoint_model || storeTier.model_id || normTier),
      priceIn: Number(storeTier.input_price_per_1m ?? fallback.priceIn),
      latency: Math.round(Number(storeTier.avg_latency_ms ?? fallback.latency)),
      role: storeTier.display_label || storeTier.specialty_focus || fallback.role || "Tier",
    };
  }
  return fallback;
}

export function renderPipelinePills(activeTierKey = null) {
  const container = $("pipeline-node-pills");
  if (!container) return;

  const anNode = $("pnode-analyzer");
  const anHtml = anNode
    ? anNode.outerHTML
    : '<span id="pnode-analyzer" class="pnode">Analyzer <span id="pnode-analyzer-state">Ready</span></span>';
  const flowHtml = '<span id="pipeline-flow-connector" class="sr-only">to</span>';

  const tiers = getActiveTiersList();
  const pillsHtml = tiers.map((t) => {
    const isSel = activeTierKey && normalizeTierKey(activeTierKey) === t.tierKey;
    const selClass = isSel ? " is-selected" : "";
    return `<button id="pnode-${t.tierKey}" type="button" class="pnode pnode-clickable${selClass}" data-tier="${t.tierKey}" title="Inspect ${escapeHtml(t.name)} in Models">${escapeHtml(t.badge)}</button>`;
  }).join("\n");

  const addBtnHtml = '<button id="topology-add-tier-btn" type="button" class="topology-add-tier-btn" aria-label="Add new tier" title="Add Tier">+</button>';

  container.innerHTML = `${anHtml}\n${flowHtml}\n${pillsHtml}\n${addBtnHtml}`;
}

export function renderDrawerSpecs(activeTierKey = null) {
  const grid = $("ribbon-drawer-grid") || $(".ribbon-drawer-grid");
  if (!grid) return;

  const tiers = getActiveTiersList();
  const cardsHtml = tiers.map((t) => {
    const spec = getTierSpec(t.tierKey);
    const isSel = activeTierKey && normalizeTierKey(activeTierKey) === t.tierKey;
    const selClass = isSel ? " is-selected" : "";
    const hueIdx = (t.tierNum - 1) % 8;
    return `
      <button id="dnode-${t.tierKey}" type="button" class="drawer-tier-spec${selClass}" data-tier="${t.tierKey}">
        <div class="drawer-tier-top">
          <span class="tier-pill tier-hue-${hueIdx}" data-tier="${t.tierKey}">${escapeHtml(t.badge)}</span>
          <span class="text-muted">${escapeHtml(spec.role)}</span>
        </div>
        <div class="drawer-tier-model">${escapeHtml(spec.model)}</div>
        <div class="drawer-tier-stats">$${spec.priceIn.toFixed(3)}/1M &middot; ${spec.latency} ms</div>
      </button>
    `;
  }).join("\n");

  const addCardHtml = `
    <button id="drawer-add-tier-btn" type="button" class="drawer-add-tier-card" aria-label="Add new tier" title="Add Tier">
      <span class="topology-add-tier-btn">+</span>
      <span>Add Tier</span>
    </button>
  `;

  grid.innerHTML = `${cardsHtml}\n${addCardHtml}`;
}

function clearTierStates() {
  $$(".pnode").forEach((el) => {
    el.classList.remove("is-active", "is-selected", "is-escalated");
  });
}

export function resetPipelineRibbon() {
  renderPipelinePills(null);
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
    const count = (Array.isArray(AppStore.tiers) && AppStore.tiers.length > 0)
      ? AppStore.tiers.length
      : 6;
    msg.textContent = `Detected ${info.task_type || "general"} (${info.complexity || "medium"}) — ranking ${count} tiers`;
  }
}

export function updatePipelineRouting(data) {
  clearTierStates();
  const tierKey = normalizeTierKey(data?.tier || data?.target_tier || data?.selected_model);
  const dot = $("pipeline-status-dot");
  if (dot) dot.className = "pipeline-status-dot routing";

  let node = $(`pnode-${tierKey}`);
  if (!node) {
    renderPipelinePills(tierKey);
    node = $(`pnode-${tierKey}`);
  }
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
  let node = $(`pnode-${tierKey}`);
  if (!node) {
    renderPipelinePills(tierKey);
    node = $(`pnode-${tierKey}`);
  }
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

  renderPipelinePills(null);
  renderDrawerSpecs(null);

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
    const addBtn = e.target.closest("#topology-add-tier-btn, #drawer-add-tier-btn, .topology-add-tier-btn, .drawer-add-tier-card");
    if (addBtn) {
      emitAppEvent("navigate:registry", { action: "add_tier" });
      return;
    }

    const tierBtn = e.target.closest(".pnode-clickable[data-tier], .drawer-tier-spec[data-tier]");
    if (!tierBtn) return;
    const tier = tierBtn.getAttribute("data-tier");
    if (tier) {
      emitAppEvent("navigate:registry", { tier });
    }
  });

  subscribeStore("tiers", () => {
    renderPipelinePills(null);
    renderDrawerSpecs(null);
    if (!AppStore.isStreaming) {
      const msg = $("pipeline-status-msg");
      if (msg) msg.textContent = formatQuietStatus();
    }
  });

  subscribeStore("models", () => {
    renderPipelinePills(null);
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
}
