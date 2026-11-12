/**
 * @file registry.js
 * @description Single-Sourced Model Catalog, Tier Playbook, Provider Health Strip & Chat Handoff.
 * Prices, latencies, and context windows match `backend/app/registry.py` verbatim.
 */

import { $, escapeHtml, formatTierBadge, normalizeTierKey, shortModelName, showToast } from "./utils.js";
import { AppStore, emitAppEvent, subscribeStore } from "./store.js";
import { fetchBenchmarkMatrix, fetchModels, fetchProvidersHealth, testProviderConnection } from "./api.js";

export const CANONICAL_FALLBACK_MODELS = [
  {
    id: "gemini:gemini-3.5-flash-lite",
    name: "Gemini 3.5 Flash-Lite",
    provider: "gemini",
    tier: "tier_1",
    quality_score: 0.82,
    reasoning_score: 0.78,
    coding_score: 0.78,
    input_price_per_1m: 0.075,
    output_price_per_1m: 0.30,
    avg_latency_ms: 300,
    max_context_tokens: 1048576,
    best_for: "Quick definitions, summaries, formatting, and short factual Q&A.",
  },
  {
    id: "groq:openai/gpt-oss-20b",
    name: "GPT-OSS 20B",
    provider: "groq",
    tier: "tier_2",
    quality_score: 0.84,
    reasoning_score: 0.80,
    coding_score: 0.82,
    input_price_per_1m: 0.075,
    output_price_per_1m: 0.30,
    avg_latency_ms: 200,
    max_context_tokens: 131072,
    best_for: "Ultra-fast everyday chat, brainstorming, and snappy multi-turn follow-ups.",
  },
  {
    id: "gemini:gemini-3.6-flash",
    name: "Gemini 3.6 Flash",
    provider: "gemini",
    tier: "tier_3",
    quality_score: 0.88,
    reasoning_score: 0.85,
    coding_score: 0.86,
    input_price_per_1m: 0.150,
    output_price_per_1m: 0.60,
    avg_latency_ms: 450,
    max_context_tokens: 1048576,
    best_for: "Long-document synthesis, comparisons, and balanced analysis.",
  },
  {
    id: "groq:qwen/qwen3.8-27b",
    name: "Qwen 3.8 27B",
    provider: "groq",
    tier: "tier_4",
    quality_score: 0.92,
    reasoning_score: 0.88,
    coding_score: 0.96,
    input_price_per_1m: 0.800,
    output_price_per_1m: 4.00,
    avg_latency_ms: 320,
    max_context_tokens: 131072,
    best_for: "Code generation, debugging, SQL queries, and refactoring.",
  },
  {
    id: "groq:openai/gpt-oss-120b",
    name: "GPT-OSS 120B",
    provider: "groq",
    tier: "tier_5",
    quality_score: 0.96,
    reasoning_score: 0.97,
    coding_score: 0.92,
    input_price_per_1m: 0.150,
    output_price_per_1m: 0.60,
    avg_latency_ms: 480,
    max_context_tokens: 131072,
    best_for: "Mathematical proofs, logic puzzles, and deep architectural reasoning.",
  },
  {
    id: "gemini:gemini-3.8-flash",
    name: "Gemini 3.8 Flash",
    provider: "gemini",
    tier: "tier_6",
    quality_score: 0.97,
    reasoning_score: 0.95,
    coding_score: 0.94,
    input_price_per_1m: 0.300,
    output_price_per_1m: 1.20,
    avg_latency_ms: 600,
    max_context_tokens: 1048576,
    best_for: "Frontier precision on subtle edge cases, escalations, and complex instructions.",
  },
  {
    id: "gemini:gemini-3.1-flash-lite",
    name: "Gemini 3.1 Flash-Lite",
    provider: "gemini",
    tier: "tier_1",
    quality_score: 0.82,
    reasoning_score: 0.80,
    coding_score: 0.80,
    input_price_per_1m: 0.050,
    output_price_per_1m: 0.20,
    avg_latency_ms: 250,
    max_context_tokens: 1000000,
    best_for: "Ultra-budget lightweight classification and short extractions.",
  },
];

export const TIER_GUIDELINE_DATA = [
  {
    tier: "tier_1",
    title: "Tier 1 · Fast Routine",
    bestFor: "Lightweight Q&A, concise summaries, formatting, and classification.",
    examples: [
      "Define idempotency in REST APIs in two sentences.",
      "Turn these bullet notes into a short standup update.",
    ],
  },
  {
    tier: "tier_2",
    title: "Tier 2 · Fast General",
    bestFor: "Sub-second conversational follow-ups and quick idea generation.",
    examples: [
      "Give me 4 edge cases to test in a rate limiter.",
      "Explain eventual consistency cleanly.",
    ],
  },
  {
    tier: "tier_3",
    title: "Tier 3 · Balanced Synthesis",
    bestFor: "Multi-factor comparisons, trade-off memos, and long-context reading.",
    examples: [
      "Compare Redis Streams vs Kafka for an early-stage event pipeline.",
    ],
  },
  {
    tier: "tier_4",
    title: "Tier 4 · Code & Tech",
    bestFor: "Algorithms, debugging stack traces, SQL tuning, and system code.",
    examples: [
      "Write a thread-safe Python LRU cache with TTL expiration.",
    ],
  },
  {
    tier: "tier_5",
    title: "Tier 5 · Deep Reasoning",
    bestFor: "Formal proofs, step-by-step verification, and root-cause analysis.",
    examples: [
      "Prove that sqrt(2) is irrational and outline the contradiction step.",
    ],
  },
  {
    tier: "tier_6",
    title: "Tier 6 · Frontier Verification",
    bestFor: "High-stakes prompts and automatic escalation when lower tiers are uncertain.",
    examples: [
      "Design a zero-downtime shard migration plan with rollback invariants.",
    ],
  },
];

function getBestForCopy(model) {
  if (model.best_for) return model.best_for;
  const fallback = CANONICAL_FALLBACK_MODELS.find(
    (m) => m.id === model.id || normalizeTierKey(m.tier) === normalizeTierKey(model.tier)
  );
  return fallback?.best_for || "Adaptive general-purpose workload.";
}

function getTryPromptForModel(model) {
  const tierKey = normalizeTierKey(model.tier);
  const guide = TIER_GUIDELINE_DATA.find((g) => g.tier === tierKey);
  return guide?.examples?.[0] || `Explain when ${shortModelName(model.name || model.id)} should be selected.`;
}

export function updateRegistrySummaryMetrics(models) {
  const list = Array.isArray(models) && models.length ? models : CANONICAL_FALLBACK_MODELS;
  const inPrices = list.map((m) => Number(m.input_price_per_1m ?? m.input_price_per_mtok ?? m.input_cost_per_1m ?? 0)).filter((n) => n > 0);
  const lats = list.map((m) => Number(m.avg_latency_ms ?? m.expected_latency_ms ?? m.latency_ms ?? 0)).filter((n) => n > 0);
  const ctxs = list.map((m) => Number(m.max_context_tokens ?? m.context_window ?? 0)).filter((n) => n > 0);

  if ($("reg-total-models")) $("reg-total-models").textContent = String(list.length);
  if ($("reg-price-range") && inPrices.length) {
    $("reg-price-range").textContent = `$${Math.min(...inPrices).toFixed(3)} – $${Math.max(...inPrices).toFixed(3)}`;
  }
  if ($("reg-min-lat") && lats.length) {
    $("reg-min-lat").textContent = `${Math.round(Math.min(...lats))} ms`;
  }
  if ($("reg-max-context") && ctxs.length) {
    const maxCtx = Math.max(...ctxs);
    $("reg-max-context").textContent = maxCtx >= 1000000 ? `${(maxCtx / 1000000).toFixed(1)}M` : `${Math.round(maxCtx / 1024)}K`;
  }
}

function scrollToFocusedRegistryRow() {
  if (typeof document === "undefined" || AppStore.activeView !== "registry") return;
  if (!AppStore.focusedTier && !AppStore.focusedModelId) return;
  const tbody = $("registry-table-body");
  const targetRow = tbody?.querySelector(".registry-row-focused")
    || $("tier-guidelines-grid")?.querySelector(".tier-guide-card.is-highlighted");
  if (targetRow && typeof targetRow.scrollIntoView === "function") {
    requestAnimationFrame(() => {
      targetRow.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
}

export function renderRegistryTable(models) {
  const tbody = $("registry-table-body");
  if (!tbody) return;
  const list = Array.isArray(models) && models.length ? models : CANONICAL_FALLBACK_MODELS;
  const focusedTier = AppStore.focusedTier ? normalizeTierKey(AppStore.focusedTier) : null;
  const focusedModel = AppStore.focusedModelId ? String(AppStore.focusedModelId).trim() : null;

  const matchesModelEntry = (m) => {
    if (!focusedModel) return false;
    return (
      m.model_id === focusedModel
      || m.endpoint_model === focusedModel
      || m.id === focusedModel
      || shortModelName(m.endpoint_model || m.model_id || m.id) === shortModelName(focusedModel)
    );
  };
  const anyModelMatched = focusedModel ? list.some(matchesModelEntry) : false;

  const lats = list.map((m) => Number(m.avg_latency_ms ?? m.expected_latency_ms ?? m.latency_ms ?? 0)).filter((n) => n > 0);
  const minLat = lats.length ? Math.min(...lats) : 200;
  const maxLat = Math.max(800, ...lats, 1);

  tbody.innerHTML = list.map((m) => {
    const tierKey = normalizeTierKey(m.tier);
    const tierBadge = formatTierBadge(tierKey);
    const quality = Number(m.quality_score ?? m.quality ?? 0.85);
    const qPct = Math.round(quality * 100);
    const inP = Number(m.input_price_per_1m ?? m.input_price_per_mtok ?? m.input_cost_per_1m ?? 0);
    const outP = Number(m.output_price_per_1m ?? m.output_price_per_mtok ?? m.output_cost_per_1m ?? 0);
    const lat = Math.round(Number(m.avg_latency_ms ?? m.expected_latency_ms ?? m.latency_ms ?? 0));
    const speedScore = lat > 0 ? Math.max(0.15, Math.min(1, 1 - (lat - minLat) / Math.max(1, maxLat))) : 0.5;
    const ctx = Number(m.max_context_tokens ?? m.context_window ?? 131072);
    const ctxLabel = ctx >= 1000000 ? "1.0M" : `${Math.round(ctx / 1024)}K`;
    const isFocused = matchesModelEntry(m)
      || ((!focusedModel || !anyModelMatched) && focusedTier && tierKey === focusedTier);
    const tryPrompt = getTryPromptForModel(m);

    return `
      <tr class="${isFocused ? "registry-row-focused" : ""}" data-tier-row="${escapeHtml(tierKey)}" data-model-id="${escapeHtml(m.model_id || m.id || "")}" data-endpoint-model="${escapeHtml(m.endpoint_model || "")}">
        <td><span class="tier-pill" data-tier="${escapeHtml(tierKey)}">${escapeHtml(tierBadge)}</span></td>
        <td>
          <div class="registry-model-name">${escapeHtml(m.name || shortModelName(m.endpoint_model || m.model_id || m.id))}</div>
          <div class="registry-model-id">${escapeHtml(m.endpoint_model || m.model_id || m.id || "")}</div>
        </td>
        <td>${escapeHtml(m.provider || "api")}</td>
        <td>${escapeHtml(getBestForCopy(m))}</td>
        <td>
          <div class="quality-cell">
            <div class="meter-track"><div class="meter-bar" data-meter-val="${quality.toFixed(2)}"></div></div>
            <span class="mono">${qPct}%</span>
          </div>
        </td>
        <td class="num">$${inP.toFixed(3)} / $${outP.toFixed(2)}</td>
        <td class="num">
          <div class="latency-cell">
            <div class="meter-track"><div class="meter-bar" data-meter-val="${speedScore.toFixed(2)}"></div></div>
            <span class="mono">${lat > 0 ? `${lat} ms` : "—"}</span>
          </div>
        </td>
        <td class="num">${ctxLabel}</td>
        <td class="text-right">
          <button type="button" class="btn-secondary btn-sm" data-try-prompt="${escapeHtml(tryPrompt)}" data-tier="${escapeHtml(tierKey)}">Try in chat</button>
        </td>
      </tr>`;
  }).join("");

  tbody.querySelectorAll("[data-meter-val]").forEach((bar) => {
    bar.style.setProperty("--meter-scale", bar.getAttribute("data-meter-val") || "0");
  });

  scrollToFocusedRegistryRow();
}

export function renderTierGuidelines() {
  const grid = $("tier-guidelines-grid");
  if (!grid) return;
  const focusedTier = AppStore.focusedTier ? normalizeTierKey(AppStore.focusedTier) : null;

  grid.innerHTML = TIER_GUIDELINE_DATA.map((g) => `
    <article class="tier-guide-card${focusedTier === g.tier ? " is-highlighted" : ""}" data-guide-tier="${escapeHtml(g.tier)}">
      <div class="tier-guide-header">
        <strong>${escapeHtml(g.title)}</strong>
        <span class="tier-pill" data-tier="${escapeHtml(g.tier)}">${escapeHtml(formatTierBadge(g.tier))}</span>
      </div>
      <p class="tier-guide-bestfor">${escapeHtml(g.bestFor)}</p>
      <div class="tier-guide-examples">
        ${g.examples.map((ex) => `
          <button type="button" class="tier-example-chip" data-try-prompt="${escapeHtml(ex)}" data-tier="${escapeHtml(g.tier)}">${escapeHtml(ex)}</button>
        `).join("")}
      </div>
    </article>
  `).join("");
}

export function renderProviderPingStrip(providers) {
  const strip = $("provider-ping-strip");
  if (!strip) return;
  const entries = Array.isArray(providers)
    ? providers
    : Object.entries(providers || {})
        .filter(([name, info]) => name !== "overall_status" && info && typeof info === "object")
        .map(([name, info]) => ({ name, ...info }));

  if (!entries.length) {
    strip.innerHTML = `<span class="text-muted">Configure provider API keys in Settings to activate live endpoints.</span>`;
    return;
  }

  strip.innerHTML = entries.map((p) => {
    const provName = p.name || p.provider || "provider";
    const provKey = String(p.provider || p.name || "").toLowerCase();
    const statusRaw = String(p.status || "").toLowerCase();
    const ok = Boolean(
      statusRaw === "connected"
      || p.available === true
      || p.configured === true
      || p.healthy === true
      || p.ok === true
      || statusRaw === "ok"
      || statusRaw === "healthy"
    );
    const lat = p.latency_ms ? ` · ${Math.round(p.latency_ms)} ms` : "";
    const statusText = ok
      ? `Connected${lat}`
      : (statusRaw === "error" ? "Error" : (statusRaw === "disabled" ? "Disabled" : "Key needed"));
    const dotCls = ok ? "ok" : (statusRaw === "error" ? "err" : "warn");
    return `
      <span class="provider-pill" data-provider-pill="${escapeHtml(provKey)}">
        <span class="status-dot ${dotCls}"></span>
        <span>${escapeHtml(provName)}</span>
        <span class="text-muted" data-provider-status>${escapeHtml(statusText)}</span>
        <button type="button" class="provider-ping-btn" data-ping-provider="${escapeHtml(provKey)}" aria-label="Ping ${escapeHtml(provName)}">Ping</button>
      </span>`;
  }).join("");
}

export async function checkProviderHealth() {
  try {
    const data = await fetchProvidersHealth();
    const list = data?.providers || data || [];
    AppStore.providersHealth = list;
    renderProviderPingStrip(list);
    return list;
  } catch {
    renderProviderPingStrip([]);
    return [];
  }
}

export async function loadRegistryModels() {
  let list = CANONICAL_FALLBACK_MODELS;
  try {
    const [modelsRes, matrixRes] = await Promise.allSettled([
      fetchModels(),
      fetchBenchmarkMatrix(),
    ]);

    const matrixRows = matrixRes.status === "fulfilled" && Array.isArray(matrixRes.value?.matrix)
      ? matrixRes.value.matrix
      : [];
    if (matrixRes.status === "fulfilled" && matrixRes.value) {
      AppStore.benchmarkMatrix = matrixRes.value;
    }
    const matrixById = new Map();
    for (const row of matrixRows) {
      if (row?.model_id) matrixById.set(row.model_id, row);
    }

    const modelsData = modelsRes.status === "fulfilled" ? modelsRes.value : null;
    const raw = Array.isArray(modelsData) ? modelsData : (modelsData?.models || []);
    if (raw.length) {
      list = raw.map((m) => {
        const tierKey = normalizeTierKey(m.tier);
        const fb = CANONICAL_FALLBACK_MODELS.find(
          (c) => (m.endpoint_model && c.id.includes(m.endpoint_model))
            || (m.model_id && c.id === m.model_id)
            || normalizeTierKey(c.tier) === tierKey
        ) || {};
        const mx = matrixById.get(m.model_id) || matrixById.get(m.id) || {};
        return {
          ...fb,
          ...mx,
          ...m,
          id: m.id || m.model_id || fb.id,
          name: shortModelName(m.endpoint_model || m.name || mx.name || fb.name),
          quality_score: m.quality_score ?? m.quality ?? mx.quality ?? fb.quality_score ?? 0.85,
          input_price_per_1m: m.input_price_per_1m ?? m.input_price_per_mtok ?? m.input_cost_per_1m ?? mx.input_price_per_mtok ?? fb.input_price_per_1m ?? 0,
          output_price_per_1m: m.output_price_per_1m ?? m.output_price_per_mtok ?? m.output_cost_per_1m ?? mx.output_price_per_mtok ?? fb.output_price_per_1m ?? 0,
          avg_latency_ms: m.avg_latency_ms ?? m.expected_latency_ms ?? m.latency_ms ?? mx.expected_latency_ms ?? fb.avg_latency_ms ?? 0,
          max_context_tokens: m.max_context_tokens ?? m.context_window ?? mx.context_window ?? fb.max_context_tokens ?? 131072,
        };
      });
    } else if (matrixRows.length) {
      list = matrixRows.map((mx) => {
        const tierKey = normalizeTierKey(mx.tier);
        const fb = CANONICAL_FALLBACK_MODELS.find((c) => normalizeTierKey(c.tier) === tierKey) || {};
        return {
          ...fb,
          ...mx,
          id: mx.model_id || fb.id,
          name: shortModelName(mx.name || fb.name || mx.model_id),
          quality_score: mx.quality ?? fb.quality_score ?? 0.85,
          input_price_per_1m: mx.input_price_per_mtok ?? fb.input_price_per_1m ?? 0,
          output_price_per_1m: mx.output_price_per_mtok ?? fb.output_price_per_1m ?? 0,
          avg_latency_ms: mx.expected_latency_ms ?? fb.avg_latency_ms ?? 0,
          max_context_tokens: mx.context_window ?? fb.max_context_tokens ?? 131072,
        };
      });
    }
  } catch {
    // Fallback list matches backend registry verbatim
  }
  AppStore.models = list;
  updateRegistrySummaryMetrics(list);
  renderRegistryTable(list);
  renderTierGuidelines();
  return list;
}

const TIER_STRATEGY_HINT = {
  tier_1: "lowest_cost",
  tier_2: "fastest",
  tier_3: "balanced",
  tier_4: "balanced",
  tier_5: "highest_quality",
  tier_6: "highest_quality",
};

let _wired = false;
export function setupModelRegistryView() {
  if (_wired || typeof document === "undefined") return;
  _wired = true;

  $("refresh-registry-btn")?.addEventListener("click", async () => {
    await Promise.all([loadRegistryModels(), checkProviderHealth()]);
    showToast("Model catalog refreshed", "info");
  });

  $("view-registry")?.addEventListener("click", async (e) => {
    const pingBtn = e.target.closest("[data-ping-provider]");
    if (pingBtn) {
      const prov = pingBtn.getAttribute("data-ping-provider");
      if (!prov) return;
      pingBtn.disabled = true;
      const prevLabel = pingBtn.textContent;
      pingBtn.textContent = "Pinging...";
      try {
        const res = await testProviderConnection(prov);
        const ok = Boolean(res?.ok || res?.connected || res?.status === "connected" || res?.status === "ok");
        const pill = pingBtn.closest("[data-provider-pill]");
        const dot = pill?.querySelector(".status-dot");
        const statusSpan = pill?.querySelector("[data-provider-status]");
        if (dot) dot.className = `status-dot ${ok ? "ok" : "err"}`;
        if (statusSpan) {
          statusSpan.textContent = ok
            ? `Connected${res?.latency_ms ? ` · ${Math.round(res.latency_ms)} ms` : ""}`
            : (res?.message || "Connection failed");
        }
        showToast(
          ok
            ? `${prov} connected${res?.latency_ms ? ` (${Math.round(res.latency_ms)} ms)` : ""}`
            : (res?.message || `${prov} ping failed`),
          ok ? "success" : "error"
        );
      } catch (err) {
        showToast(err?.message || `Failed to ping ${prov}`, "error");
      } finally {
        pingBtn.disabled = false;
        pingBtn.textContent = prevLabel || "Ping";
      }
      return;
    }

    const tryBtn = e.target.closest("[data-try-prompt]");
    if (!tryBtn) return;
    const prompt = tryBtn.getAttribute("data-try-prompt");
    const tier = tryBtn.getAttribute("data-tier") || null;
    const strategy = tier ? (TIER_STRATEGY_HINT[normalizeTierKey(tier)] || "balanced") : undefined;
    if (prompt) {
      emitAppEvent("composer:prefill", { prompt, tier, strategy, newSession: true });
    }
  });

  const refreshFocus = () => {
    renderRegistryTable(AppStore.models);
    renderTierGuidelines();
  };
  subscribeStore("focusedTier", refreshFocus);
  subscribeStore("focusedModelId", refreshFocus);
  subscribeStore("activeView", ({ value }) => {
    if (value === "registry") scrollToFocusedRegistryRow();
  });
}
