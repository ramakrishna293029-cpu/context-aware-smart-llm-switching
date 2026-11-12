/**
 * @file modals.js
 * @description Native <dialog> controllers for Provider Settings (with inline confirms &
 * Memory-Only privacy toggle) and Decision Trace Inspector (5-stage waterfall, fixed
 * `uncertainty ?? exploration`, server 16D fallback, pruned reasons & copy JSON).
 */

import { SettingsManager } from "./storage.js";
import {
  autoOptimizeTiers,
  fetchOpenRouterCredits,
  fetchRequestTrace,
  fetchRoutePreview,
  getTiers,
  syncOpenRouterCatalog,
  testProviderConnection,
} from "./api.js";
import {
  $,
  $$,
  buildHelpTipHtml,
  copyToClipboard,
  escapeHtml,
  formatLatency,
  formatMoney,
  formatTierBadge,
  normalizeTierKey,
  setupHelpTipDelegation,
  shortModelName,
  showToast,
} from "./utils.js";
import { createDialogController } from "./components/dialog.js";
import { AppStore, emitAppEvent, setTiers } from "./store.js";

let _settingsDialog = null;
let _inspectorDialog = null;
let _autoOptimizeDialog = null;
let _lastTraceJson = "";

const FEATURE_LABELS_16D = [
  "Prompt length", "Question marks", "Code syntax density", "Reasoning markers",
  "Math / proof signals", "Constraint strictness", "Multi-step count", "Technical vocabulary",
  "Instruction depth", "Domain specificity", "Conversational tone", "Debug / error stack",
  "Latency sensitivity", "Long context load", "Ambiguity", "Creative synthesis",
];

function computeFallback16D(query = "") {
  const q = String(query);
  const len = Math.min(1, q.length / 600);
  const code = /```|def |function |class |SELECT |import |=>/i.test(q) ? 0.85 : 0.1;
  const reason = /prove|why|analyze|tradeoff|compare|deduce/i.test(q) ? 0.82 : 0.18;
  const math = /sqrt|integral|matrix|theorem|equation|\$/i.test(q) ? 0.78 : 0.08;
  const errSig = /error|traceback|exception|bug|fail/i.test(q) ? 0.8 : 0.05;
  const vals = [len, q.includes("?") ? 0.6 : 0.2, code, reason, math, 0.35, 0.4, (code + reason) / 2, len * 0.8, 0.45, 0.3, errSig, 0.4, len * 0.5, 0.25, 0.3];
  return FEATURE_LABELS_16D.map((label, i) => ({ label, value: vals[i] }));
}

export async function populateSettingsForm() {
  const settings = await SettingsManager.load();
  const keys = settings.apiKeys || {};
  const endpoints = settings.customEndpoints || {};
  const pModels = settings.providerModels || {};
  const prefs = settings.preferences || {};

  const setVal = (id, v) => {
    const el = $(id);
    if (el) el.value = v || "";
  };

  setVal("key-gemini", keys.gemini);
  setVal("key-groq", keys.groq);
  setVal("key-openrouter", keys.openrouter);
  setVal("key-openai", keys.openai);
  setVal("key-custom", keys.custom);
  setVal("url-custom", endpoints.custom);
  setVal("model-custom", pModels.custom);

  setVal("model-gemini-tier1", pModels.geminiTier1);
  setVal("model-gemini-tier3", pModels.geminiTier3);
  setVal("model-gemini-tier6", pModels.geminiTier6);
  setVal("model-groq-tier2", pModels.groqTier2);
  setVal("model-groq-tier4", pModels.groqTier4);
  setVal("model-groq-tier5", pModels.groqTier5);

  const overrides = settings.tierOverrides || {};
  for (let i = 1; i <= 6; i++) {
    setVal(`override-tier${i}`, overrides[`tier_${i}`] || "");
  }

  const persistSel = $("pref-key-persistence");
  if (persistSel) persistSel.value = prefs.keyPersistence || "encrypted";
  const fallbackChk = $("pref-auto-fallback");
  if (fallbackChk) fallbackChk.checked = prefs.allowAutoFallback !== false;
  AppStore.keyPersistence = prefs.keyPersistence || "encrypted";
  AppStore.allowAutoFallback = prefs.allowAutoFallback !== false;
}

async function collectSettingsFromForm() {
  const current = await SettingsManager.load();
  const getVal = (id) => ($(id)?.value || "").trim();

  const tierOverrides = {};
  for (let i = 1; i <= 6; i++) {
    const val = getVal(`override-tier${i}`);
    if (val) tierOverrides[`tier_${i}`] = val;
  }

  return {
    ...current,
    apiKeys: {
      gemini: getVal("key-gemini"),
      groq: getVal("key-groq"),
      openrouter: getVal("key-openrouter"),
      openai: getVal("key-openai"),
      custom: getVal("key-custom"),
    },
    customEndpoints: {
      custom: getVal("url-custom"),
    },
    providerModels: {
      ...current.providerModels,
      geminiTier1: getVal("model-gemini-tier1") || "gemini-3.5-flash-lite",
      geminiTier3: getVal("model-gemini-tier3") || "gemini-3.6-flash",
      geminiTier6: getVal("model-gemini-tier6") || "gemini-3.8-flash",
      groqTier2: getVal("model-groq-tier2") || "openai/gpt-oss-20b",
      groqTier4: getVal("model-groq-tier4") || "qwen/qwen3.8-27b",
      groqTier5: getVal("model-groq-tier5") || "openai/gpt-oss-120b",
      custom: getVal("model-custom"),
    },
    tierOverrides,
    preferences: {
      ...current.preferences,
      theme: AppStore.theme || current.preferences?.theme || "dark",
      strategy: AppStore.strategy || current.preferences?.strategy || "balanced",
      keyPersistence: $("pref-key-persistence")?.value || "encrypted",
      allowAutoFallback: $("pref-auto-fallback") ? Boolean($("pref-auto-fallback").checked) : true,
    },
  };
}

export function openSettingsModal(triggerEl = null) {
  populateSettingsForm().then(() => {
    _settingsDialog?.open(triggerEl);
  });
}

let _settingsWired = false;
export function setupSettingsModal(onSaved, onHealthCheck) {
  const dialog = $("settings-modal");
  if (!dialog || _settingsWired) return;
  _settingsWired = true;

  _settingsDialog = createDialogController(dialog, {
    onClose() {
      $("settings-inline-confirm")?.classList.add("hidden");
    },
  });

  $("header-settings-btn")?.addEventListener("click", (e) => openSettingsModal(e.currentTarget));
  $("open-settings-btn")?.addEventListener("click", (e) => openSettingsModal(e.currentTarget));
  $("close-settings-btn")?.addEventListener("click", () => _settingsDialog.close());

  // Tab switching
  dialog.querySelectorAll(".settings-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-tab");
      dialog.querySelectorAll(".settings-tab").forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      dialog.querySelectorAll(".settings-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
    });
  });

  // OpenRouter Catalog Sync & Credits Check
  const syncBtn = $("btn-sync-openrouter");
  syncBtn?.addEventListener("click", async () => {
    syncBtn.disabled = true;
    const badge = $("status-openrouter-sync");
    if (badge) {
      badge.className = "status-test-badge warn";
      badge.textContent = "Syncing...";
    }
    try {
      const res = await syncOpenRouterCatalog();
      if (badge) {
        badge.className = "status-test-badge ok";
        const count = res?.synced_count ?? res?.count ?? res?.models_count ?? "catalog";
        badge.textContent = `Synced ${count}`;
      }
      showToast("OpenRouter catalog synchronized", "info");
    } catch (err) {
      if (badge) {
        badge.className = "status-test-badge err";
        badge.textContent = err.message || "Sync failed";
      }
    } finally {
      syncBtn.disabled = false;
    }
  });

  const creditsBtn = $("btn-check-openrouter-credits");
  creditsBtn?.addEventListener("click", async () => {
    creditsBtn.disabled = true;
    const el = $("status-openrouter-credits");
    if (el) el.textContent = "Checking credits...";
    try {
      const res = await fetchOpenRouterCredits();
      if (el) {
        const rawUsage = res?.usage ?? res?.data?.total_usage ?? res?.total_usage;
        const rawLimit = res?.limit ?? res?.data?.limit;
        const usage = rawUsage != null ? `$${Number(rawUsage).toFixed(2)}` : null;
        const limit = rawLimit != null ? `$${Number(rawLimit).toFixed(2)}` : null;
        el.textContent = limit ? `Usage: ${usage ?? '$0.00'} / ${limit}` : (usage ? `Usage: ${usage}` : (res?.label ? `Account: ${res.label}` : "Account active"));
      }
    } catch (err) {
      if (el) el.textContent = err.message || "Failed to fetch credits";
    } finally {
      creditsBtn.disabled = false;
    }
  });

  $("btn-openrouter-to-models")?.addEventListener("click", () => {
    _settingsDialog?.close();
    emitAppEvent("view:change", { view: "registry" });
  });

  // Mask toggles
  dialog.querySelectorAll(".btn-toggle-mask").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = $(btn.getAttribute("data-target"));
      if (!input) return;
      const hidden = input.type === "password";
      input.type = hidden ? "text" : "password";
      btn.textContent = hidden ? "Hide" : "Show";
    });
  });

  // Provider connection tests
  dialog.querySelectorAll(".btn-test-conn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const provider = btn.getAttribute("data-provider");
      const badge = $(`status-${provider}-test`);
      if (badge) {
        badge.className = "status-test-badge warn";
        badge.textContent = "Testing...";
      }
      // Save current form temporarily in SettingsManager cache so header injection includes new key
      const draft = await collectSettingsFromForm();
      await SettingsManager.save(draft);

      const testPayload = {
        provider,
        api_key: draft.apiKeys?.[provider] || undefined,
        base_url: provider === "custom" ? (draft.customEndpoints?.custom || undefined) : undefined,
        model: provider === "custom" ? (draft.providerModels?.custom || undefined) : undefined,
      };

      try {
        const res = await testProviderConnection(provider, testPayload);
        const ok = Boolean(res?.ok || res?.connected || res?.healthy || res?.status === "connected" || res?.status === "ok");
        if (badge) {
          badge.className = `status-test-badge ${ok ? "ok" : "err"}`;
          badge.textContent = ok
            ? `Connected${res?.latency_ms ? ` (${Math.round(res.latency_ms)} ms)` : ""}`
            : (res?.message || "Connection check failed");
        }
      } catch (err) {
        if (badge) {
          badge.className = "status-test-badge err";
          badge.textContent = err?.message || "Connection failed";
        }
      }
    });
  });

  // Immediate Memory-Only persistence wipe on dropdown toggle
  $("pref-key-persistence")?.addEventListener("change", async (e) => {
    const mode = e.target.value;
    AppStore.keyPersistence = mode;
    if (mode === "memory") {
      SettingsManager.clearPersistedKeys();
      showToast("Persisted API keys wiped from disk — Memory-Only active for this tab", "info");
    }
  });

  $("pref-auto-fallback")?.addEventListener("change", (e) => {
    AppStore.allowAutoFallback = Boolean(e.target.checked);
  });

  // Inline confirmation bar for destructive settings actions
  const confirmBar = $("settings-inline-confirm");
  const confirmText = $("settings-confirm-text");
  let pendingConfirmAction = null;

  const askInlineConfirm = (text, actionFn) => {
    pendingConfirmAction = actionFn;
    if (confirmText) confirmText.textContent = text;
    confirmBar?.classList.remove("hidden");
  };

  $("settings-confirm-no")?.addEventListener("click", () => {
    pendingConfirmAction = null;
    confirmBar?.classList.add("hidden");
  });

  $("settings-confirm-yes")?.addEventListener("click", async () => {
    const fn = pendingConfirmAction;
    pendingConfirmAction = null;
    confirmBar?.classList.add("hidden");
    if (fn) await fn();
  });

  $("clear-keys-btn")?.addEventListener("click", () => {
    askInlineConfirm("Clear all saved API keys and custom endpoints?", async () => {
      const next = await SettingsManager.clearKeys();
      await populateSettingsForm();
      onSaved?.(next);
      onHealthCheck?.();
      showToast("API keys cleared", "info");
    });
  });

  $("reset-settings-btn")?.addEventListener("click", () => {
    askInlineConfirm("Reset all provider keys, model overrides, and preferences to defaults?", async () => {
      const next = await SettingsManager.resetAll();
      await populateSettingsForm();
      AppStore.allowAutoFallback = next.preferences?.allowAutoFallback !== false;
      AppStore.keyPersistence = next.preferences?.keyPersistence || "encrypted";
      onSaved?.(next);
      onHealthCheck?.();
      showToast("Settings reset to defaults", "info");
    });
  });

  $("save-settings-btn")?.addEventListener("click", async () => {
    const collected = await collectSettingsFromForm();
    const saved = await SettingsManager.save(collected);
    AppStore.allowAutoFallback = saved.preferences?.allowAutoFallback !== false;
    AppStore.keyPersistence = saved.preferences?.keyPersistence || "encrypted";
    if (AppStore.keyPersistence === "memory") {
      SettingsManager.clearPersistedKeys();
    }
    onSaved?.(saved);
    onHealthCheck?.();
    _settingsDialog.close();
    showToast(
      saved.preferences?.keyPersistence === "memory"
        ? "Settings applied for this tab only (persisted keys wiped)"
        : "Settings encrypted and saved",
      "success"
    );
  });
}

function parseCandidateArms(data, modelId) {
  if (Array.isArray(data.candidates) && data.candidates.length) {
    return data.candidates;
  }
  if (Array.isArray(data.candidate_arm_scores) && data.candidate_arm_scores.length) {
    return data.candidate_arm_scores.map((item) => ({
      ...item,
      model_id: item.model_id || item.id,
      total: item.ucb_score ?? item.total,
      factors: item.factors || item,
      selected: Boolean(item.selected || (item.model_id && item.model_id === modelId)),
    }));
  }
  const scoreMap = (data.candidate_arm_scores && typeof data.candidate_arm_scores === "object")
    ? data.candidate_arm_scores
    : (data.scores && typeof data.scores === "object" ? data.scores : {});
  return Object.entries(scoreMap).map(([mid, score]) => ({
    model_id: (typeof score === "object" && score?.model_id) ? score.model_id : mid,
    total: typeof score === "number" ? score : (score?.ucb_score ?? score?.total),
    factors: typeof score === "object" ? score : undefined,
    selected: Boolean((typeof score === "object" && score?.selected) || mid === modelId),
  }));
}

function parseIneligibleModels(data) {
  const eligObj = (data.eligibility && typeof data.eligibility === "object" && !Array.isArray(data.eligibility))
    ? data.eligibility
    : null;
  const rawIneligible = eligObj && ("ineligible_models" in eligObj || "eligible_count" in eligObj)
    ? (eligObj.ineligible_models ?? data.ineligible_models)
    : data.ineligible_models;

  if (Array.isArray(rawIneligible)) {
    return rawIneligible.map((item) =>
      typeof item === "string"
        ? { model_id: item, reason: "Excluded by constraint check" }
        : { model_id: item.model_id || item.id || "Unknown", reason: item.reason || "Constraint or health check" }
    );
  }
  if (rawIneligible && typeof rawIneligible === "object") {
    return Object.entries(rawIneligible).map(([mid, reason]) => ({
      model_id: mid,
      reason: typeof reason === "string" ? reason : (reason?.reason || "Constraint or health check"),
    }));
  }
  if (eligObj && !("eligible_count" in eligObj) && !("total_evaluated" in eligObj)) {
    return Object.entries(eligObj)
      .filter(([, ok]) => ok === false)
      .map(([mid]) => ({ model_id: mid, reason: "Excluded by active latency/budget/provider check" }));
  }
  return [];
}

function renderTraceInspectorBody(data, rawQuery) {
  const modelObj = (data.selected_model && typeof data.selected_model === "object")
    ? data.selected_model
    : (data.model && typeof data.model === "object" ? data.model : null);
  const modelId = modelObj?.model_id
    || (typeof data.selected_model === "string" ? data.selected_model : "")
    || (typeof data.model === "string" ? data.model : "")
    || "Unknown model";
  const tierKey = normalizeTierKey(data.target_tier || data.tier || modelObj?.tier || modelId);
  const tierBadge = formatTierBadge(tierKey);

  // 5-stage duration waterfall (honest server timings only; "—" when 0/absent)
  const analyzerMs = Number(data.analyzer_latency_ms || 0);
  const routingMs = Number(data.routing_latency_ms || 0);
  const dispatchMs = Number(data.ttft_ms || 0);
  const genMs = Number(data.latency_ms || 0);
  const verMs = Number(data.verification_latency_ms || 0);
  const totalMs = Number(data.total_latency_ms || 0) || (analyzerMs + routingMs + genMs + verMs);
  const scaleBase = Math.max(1, totalMs, analyzerMs + routingMs + dispatchMs + genMs + verMs);

  const stages = [
    { name: "Analyzer", ms: analyzerMs },
    { name: "Router Score", ms: routingMs },
    { name: "Dispatch / TTFT", ms: dispatchMs },
    { name: "Generation", ms: genMs },
    { name: "Verification", ms: verMs },
  ];

  const stagesHtml = stages.map((st) => {
    const ratio = st.ms > 0 ? Math.max(0.03, Math.min(1, st.ms / scaleBase)) : 0;
    return `
      <div class="stage-row">
        <span>${escapeHtml(st.name)}</span>
        <div class="meter-track"><div class="meter-bar" data-meter-val="${ratio.toFixed(3)}"></div></div>
        <span class="num">${escapeHtml(formatLatency(st.ms))}</span>
      </div>`;
  }).join("");

  // Candidate Scoreboard (Array from /api/route/preview OR Object from /api/requests/{id})
  const rawCands = parseCandidateArms(data, modelId);
  const candsRows = rawCands.length
    ? rawCands.map((c) => {
        const factors = c.factors || {};
        const ucbScore = c.total ?? c.ucb_score ?? factors.ucb_score;
        const expReward = factors.expected_reward ?? c.expected_reward ?? c.linucb_score;
        const uncertainty = factors.uncertainty ?? factors.exploration ?? c.uncertainty;
        const selected = Boolean(c.selected || c.model_id === modelId);
        const cTier = normalizeTierKey(c.tier || c.model_id);
        return `
          <tr class="${selected ? "inspector-candidate-winner" : ""}">
            <td>
              <span class="tier-pill" data-tier="${escapeHtml(cTier)}">${escapeHtml(formatTierBadge(cTier))}</span>
              <span>${escapeHtml(shortModelName(c.name || c.model_id))}</span>
            </td>
            <td class="num">${ucbScore != null ? Number(ucbScore).toFixed(4) : "—"}</td>
            <td class="num">${expReward != null ? Number(expReward).toFixed(4) : "—"}</td>
            <td class="num">${uncertainty != null ? `+${Number(uncertainty).toFixed(4)}` : "—"}</td>
            <td class="num">${c.expected_cost_usd != null ? escapeHtml(formatMoney(c.expected_cost_usd)) : "—"}</td>
            <td class="num">${c.expected_latency_ms != null ? `${Math.round(c.expected_latency_ms)} ms` : "—"}</td>
          </tr>`;
      }).join("")
    : `<tr><td colspan="6" class="empty-cell">No candidate scoring trace recorded</td></tr>`;

  // Pruned / Ineligible models
  const pruned = parseIneligibleModels(data);
  const capsHelpTip = buildHelpTipHtml(
    "Hard Constraints & Caps",
    "Models exceeding your max budget, latency deadline, context window, or missing API keys are filtered out before LinUCB scoring."
  );
  const prunedHtml = pruned.length
    ? `<div class="inspector-section">
         <div class="inspector-section-head">
           <span class="inspector-section-title">Filtered / Pruned Models (${pruned.length}) ${capsHelpTip}</span>
         </div>
         <div class="pruned-list">
           ${pruned.map((p) => `
             <div class="pruned-item">
               <span>${escapeHtml(shortModelName(p.model_id || p.id || String(p)))}</span>
               <span class="text-muted">${escapeHtml(p.reason || "Constraint or health check")}</span>
             </div>
           `).join("")}
         </div>
       </div>`
    : "";

  // 16D Vector (prefer backend `feature_vector` or `context_vector`)
  const vecSource = Array.isArray(data.feature_vector) && data.feature_vector.length
    ? data.feature_vector
    : (Array.isArray(data.context_vector) && data.context_vector.length ? data.context_vector : null);
  const isServerVec = Boolean(vecSource);
  const rawVec = vecSource
    ? vecSource.slice(0, 16).map((v, idx) => ({
        label: FEATURE_LABELS_16D[idx] || `Dim ${idx + 1}`,
        value: Number(v || 0),
      }))
    : computeFallback16D(rawQuery);

  const vecHtml = rawVec.map((item) => `
    <div class="feature-chip">
      <span class="feature-chip-label" title="${escapeHtml(item.label)}">${escapeHtml(item.label)}</span>
      <span class="feature-chip-val">${item.value.toFixed(3)}</span>
    </div>
  `).join("");

  const ucbHelpTip = buildHelpTipHtml(
    "Routing Score (LinUCB)",
    "UCB Score = Expected Reward + alpha * sigma. Combines predicted quality-cost-latency fit with exploration uncertainty."
  );
  const expHelpTip = buildHelpTipHtml(
    "Exploration Bonus (alpha * sigma)",
    "Confidence width for less-tested models. Higher uncertainty boosts exploration so the bandit discovers better fits."
  );
  const vecHelpTip = buildHelpTipHtml(
    "16D Context Vector",
    "Sixteen normalized prompt signals (length, code syntax, math/proof cues, reasoning depth, ambiguity) used by the contextual bandit."
  );

  const matchedTier = (AppStore.tiers || []).find((t) => t.tier_id === tierKey || normalizeTierKey(t.tier_id) === tierKey);
  const autoRole = data.suggested_role || modelObj?.suggested_role || matchedTier?.suggested_role || "General Task Specialist";
  const paretoStatus = data.pareto_status || modelObj?.pareto_status || matchedTier?.pareto_status || "optimal";
  const isOptimal = String(paretoStatus).toLowerCase() === "optimal";
  const capabilities = data.capabilities || modelObj?.capabilities || matchedTier?.capabilities || {};
  const verifiedSources = Array.isArray(data.verified_sources)
    ? data.verified_sources
    : (matchedTier?.verified_sources || []);

  const capDims = [
    "coding", "deep_reasoning", "math_logic", "fast_routine",
    "architecture_synthesis", "long_context", "agentic_tool_use", "creative_writing",
  ];
  const capLabels = {
    coding: "Coding", deep_reasoning: "Deep Reasoning", math_logic: "Math & Logic",
    fast_routine: "Fast Routine", architecture_synthesis: "Architecture",
    long_context: "Long Context", agentic_tool_use: "Tool Use", creative_writing: "Creative Writing",
  };
  const capBarsHtml = capDims.map((dim) => {
    const val = Math.max(0, Math.min(1, Number(capabilities[dim] ?? 0.5)));
    return `
      <div class="capability-bar">
        <div class="capability-label">
          <span>${escapeHtml(capLabels[dim] || dim)}</span>
          <span class="capability-val">${val.toFixed(2)}</span>
        </div>
        <div class="meter-track"><div class="meter-bar" data-meter-val="${val.toFixed(2)}"></div></div>
      </div>`;
  }).join("");

  return `
    <div class="inspector-section">
      <div class="inspector-section-head">
        <span class="inspector-section-title">Selected Route</span>
        <div class="tier-card-actions">
          <span class="tier-pill" data-tier="${escapeHtml(tierKey)}">${escapeHtml(tierBadge)}</span>
          <span class="badge">${escapeHtml(modelObj?.name || shortModelName(modelId))}</span>
          <span class="pareto-badge ${isOptimal ? "is-optimal" : "is-dominated"}">${escapeHtml(isOptimal ? "Optimal" : "Dominated")}</span>
        </div>
      </div>
      <div class="tier-role-badge">
        <span>${escapeHtml(autoRole)}</span>
      </div>
      <p class="why-card-reason">${escapeHtml(rawQuery || "(No prompt captured)")}</p>
      <p class="form-hint">${escapeHtml(data.switch_reason || data.routing_reason || "Matched LinUCB expected reward and strategy constraints.")}</p>
      ${verifiedSources.length ? `<div class="source-chips">${verifiedSources.map((s) => `<span class="source-chip">${escapeHtml(s)}</span>`).join("")}</div>` : ""}
      <div class="capability-grid">${capBarsHtml}</div>
    </div>

    <div class="inspector-section">
      <div class="inspector-section-head">
        <span class="inspector-section-title">5-Stage Execution Waterfall</span>
        <span class="mono">${escapeHtml(formatLatency(totalMs))} total · ${escapeHtml(formatMoney(data.total_cost_usd ?? data.estimated_cost_usd ?? 0))}</span>
      </div>
      <div class="stage-waterfall">${stagesHtml}</div>
    </div>

    <div class="inspector-section">
      <div class="inspector-section-head">
        <span class="inspector-section-title">Candidate Arms &amp; LinUCB Scores ${ucbHelpTip}</span>
        <span class="form-hint">Exploration ${expHelpTip}</span>
      </div>
      <div class="table-responsive">
        <table class="data-table">
          <thead>
            <tr>
              <th>Model</th>
              <th class="text-right">UCB Score</th>
              <th class="text-right">Expected Reward</th>
              <th class="text-right">Uncertainty</th>
              <th class="text-right">Est. Cost</th>
              <th class="text-right">Est. Latency</th>
            </tr>
          </thead>
          <tbody>${candsRows}</tbody>
        </table>
      </div>
    </div>

    ${prunedHtml}

    <div class="inspector-section">
      <div class="inspector-section-head">
        <span class="inspector-section-title">16D Context Vector Signals ${vecHelpTip}</span>
        <span class="badge">${isServerVec ? "Server-Captured" : "Client-Estimated"}</span>
      </div>
      <div class="feature-vector-grid">${vecHtml}</div>
    </div>`;
}

export async function openInspectorModal(requestId, triggerEl = null, previewData = null) {
  const dialog = $("inspector-modal");
  const titleEl = $("modal-title");
  const bodyEl = $("modal-body");
  if (!dialog || !bodyEl) return;

  _inspectorDialog?.open(triggerEl);

  if (titleEl) {
    titleEl.textContent = previewData ? "Pre-Send Route Preview" : `Decision Trace #${requestId}`;
  }
  bodyEl.innerHTML = `<div class="empty-cell">Loading routing decision trace...</div>`;

  try {
    let data = previewData ? { ...previewData } : await fetchRequestTrace(requestId);

    const rawQuery = data.query || data.prompt || "";
    const hasServerVec = (Array.isArray(data.feature_vector) && data.feature_vector.length > 0)
      || (Array.isArray(data.context_vector) && data.context_vector.length > 0);
    // Enrich missing 16D vector, arm scores, or eligibility from /api/route/preview
    if ((!hasServerVec || !data.eligibility) && rawQuery) {
      try {
        const preview = await fetchRoutePreview({ query: rawQuery, strategy: data.strategy || "balanced" });
        if (!hasServerVec && Array.isArray(preview?.feature_vector)) {
          data.feature_vector = preview.feature_vector;
        }
        if (!Array.isArray(data.candidates) && !data.candidate_arm_scores && preview?.candidate_arm_scores) {
          data.candidate_arm_scores = preview.candidate_arm_scores;
        }
        if (!data.eligibility && preview?.eligibility) {
          data.eligibility = preview.eligibility;
        }
        if (!data.ineligible_models && preview?.eligibility?.ineligible_models) {
          data.ineligible_models = preview.eligibility.ineligible_models;
        }
      } catch {
        // Silent client vector fallback
      }
    }

    _lastTraceJson = JSON.stringify(data, null, 2);
    bodyEl.innerHTML = renderTraceInspectorBody(data, rawQuery);
    bodyEl.querySelectorAll("[data-meter-val]").forEach((bar) => {
      bar.style.setProperty("--meter-scale", bar.getAttribute("data-meter-val") || "0");
    });
  } catch (err) {
    _lastTraceJson = JSON.stringify({ error: err?.message }, null, 2);
    bodyEl.innerHTML = `<div class="error-recovery-card"><div class="error-recovery-title">Trace unavailable</div><div class="error-recovery-desc">${escapeHtml(err?.message || "Could not load request record.")}</div></div>`;
  }
}

let _inspectorWired = false;
export function setupInspectorModal() {
  const dialog = $("inspector-modal");
  if (!dialog || _inspectorWired) return;
  _inspectorWired = true;

  _inspectorDialog = createDialogController(dialog);
  setupHelpTipDelegation(dialog);
  $("close-inspector-btn")?.addEventListener("click", () => _inspectorDialog.close());
  $("btn-copy-inspector-json")?.addEventListener("click", async () => {
    if (_lastTraceJson && await copyToClipboard(_lastTraceJson)) {
      showToast("Decision trace JSON copied", "success");
    }
  });

  setupAutoOptimizeModal();
}

let _autoOptimizeWired = false;
export function setupAutoOptimizeModal() {
  const dialog = $("auto-optimize-modal");
  if (!dialog || _autoOptimizeWired) return;
  _autoOptimizeWired = true;

  _autoOptimizeDialog = createDialogController(dialog);

  $("close-auto-optimize-btn")?.addEventListener("click", () => _autoOptimizeDialog?.close());
  $("cancel-auto-optimize-btn")?.addEventListener("click", () => _autoOptimizeDialog?.close());

  $("apply-auto-optimize-btn")?.addEventListener("click", async () => {
    const btn = $("apply-auto-optimize-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Applying...";
    }
    try {
      await autoOptimizeTiers({ apply: true });
      const refreshed = await getTiers();
      setTiers(refreshed.tiers || []);
      _autoOptimizeDialog?.close();
      showToast("Tier hierarchy optimized and applied", "success");
    } catch (err) {
      showToast(err?.message || "Failed to apply optimization", "error");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Apply Optimization";
      }
    }
  });
}

export async function openAutoOptimizeModal(triggerEl = null) {
  const dialog = $("auto-optimize-modal");
  const body = $("auto-optimize-body");
  const applyBtn = $("apply-auto-optimize-btn");
  if (!dialog || !body) return;

  if (!_autoOptimizeDialog) {
    setupAutoOptimizeModal();
  }
  _autoOptimizeDialog?.open(triggerEl);
  body.innerHTML = `<div class="empty-cell">Calculating optimal tier progression...</div>`;
  if (applyBtn) applyBtn.disabled = true;

  try {
    const res = await autoOptimizeTiers({ apply: false });
    const diff = res.diff || [];
    const suggested = res.suggested || [];
    const changedCount = diff.filter((d) => d.changed).length;

    const diffRows = diff.map((d) => {
      const tierBadge = formatTierBadge(d.tier_id || `tier_${d.tier_order}`);
      const prevM = d.previous_model || "—";
      const suggM = d.suggested_model || "—";
      const statusLabel = d.changed ? "Changed" : "Retained";
      const statusCls = d.changed ? "status-badge warn" : "status-badge ok";
      return `
        <tr class="auto-optimize-diff-row${d.changed ? " is-changed" : ""}">
          <td><span class="tier-pill" data-tier="${escapeHtml(d.tier_id)}">${escapeHtml(tierBadge)}</span></td>
          <td>${escapeHtml(shortModelName(prevM))}</td>
          <td><strong>${escapeHtml(shortModelName(suggM))}</strong></td>
          <td><span class="badge">${escapeHtml(d.suggested_provider || "api")}</span></td>
          <td><span class="${statusCls}">${escapeHtml(statusLabel)}</span></td>
        </tr>`;
    }).join("");

    body.innerHTML = `
      <div class="auto-optimize-tradeoff-summary">
        <div class="auto-optimize-tradeoff-item">
          <span class="auto-optimize-tradeoff-label">Tiers Evaluated</span>
          <span class="auto-optimize-tradeoff-val">${suggested.length} tiers</span>
        </div>
        <div class="auto-optimize-tradeoff-item">
          <span class="auto-optimize-tradeoff-label">Recommended Shifts</span>
          <span class="auto-optimize-tradeoff-val">${changedCount} ${changedCount === 1 ? "shift" : "shifts"}</span>
        </div>
        <div class="auto-optimize-tradeoff-item">
          <span class="auto-optimize-tradeoff-label">Pareto Alignment</span>
          <span class="auto-optimize-tradeoff-val text-ok">Optimal Frontier</span>
        </div>
      </div>

      <div class="table-responsive">
        <table class="data-table auto-optimize-diff-table">
          <thead>
            <tr>
              <th>Tier</th>
              <th>Current Assignment</th>
              <th>Recommended Model</th>
              <th>Provider</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>${diffRows}</tbody>
        </table>
      </div>`;

    if (applyBtn) applyBtn.disabled = false;
  } catch (err) {
    body.innerHTML = `<div class="error-recovery-card"><div class="error-recovery-title">Optimization unavailable</div><div class="error-recovery-desc">${escapeHtml(err?.message || "Could not compute tier progression.")}</div></div>`;
  }
}
