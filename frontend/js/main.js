/**
 * @file main.js
 * @description Application Entry Point & Cross-View Coordinator.
 * Clean ES module graph with zero global `window.*` pollution.
 */

import { $, $$, formatTierBadge, humanizeError, normalizeTierKey, showToast } from "./utils.js";
import { AppStore, onAppEvent, subscribeStore } from "./store.js";
import { SettingsManager } from "./storage.js";
import { fetchHealth, getTiers } from "./api.js";
import { SessionManager } from "./session.js";
import { executeStreamingChat } from "./stream.js";
import { setupCommandPalette } from "./components/command-palette.js";
import {
  resetPipelineRibbon,
  setupRibbonToggle,
  updatePipelineAnalyzerResult,
  updatePipelineDone,
  updatePipelineRouting,
  updatePipelineToAnalyzing,
} from "./topology.js";
import {
  clearAttachedDocs,
  getAttachedDocs,
  getComposerQuery,
  getComposerStrategy,
  hideRoutePreview,
  renderComposerModePills,
  resetComposerInput,
  setComposerValue,
  setStreamingState,
  setupComposer,
  triggerImmediateRoutePreview,
  updateContextCounter,
  updateStrategyBadge,
} from "./composer.js";
import {
  appendErrorRecoveryCard,
  appendUserMessageToUI,
  buildAssistantCardElement,
  configureChatCallbacks,
  createStreamingPlaceholder,
  getTurnMeta,
  refreshWelcomeDemoBanner,
  renderActiveSessionMessages,
  setupChatInteractions,
} from "./chat.js";
import {
  renderSessionList,
  setupSidebarControls,
  updateActiveSessionHeader,
} from "./sidebar.js";
import {
  checkProviderHealth,
  loadRegistryModels,
  setupModelRegistryView,
} from "./registry.js";
import {
  loadDashboardStats,
  setupDashboardView,
  startDashboardAutoRefresh,
  stopDashboardAutoRefresh,
} from "./dashboard.js";
import {
  loadBenchmarkMatrix,
  setupBenchmarkView,
} from "./benchmark.js";
import {
  openInspectorModal,
  openSettingsModal,
  setupInspectorModal,
  setupSettingsModal,
} from "./modals.js";

let sessionManager = null;
let activeAbortController = null;
let _srTimer = null;
let _lastSrTime = 0;

function announceSr(text) {
  const el = $("sr-status");
  if (!el || !text) return;
  const now = Date.now();
  const delay = Math.max(0, 250 - (now - _lastSrTime));
  clearTimeout(_srTimer);
  _srTimer = setTimeout(() => {
    _lastSrTime = Date.now();
    el.textContent = text;
  }, delay);
}

export function applyTheme(theme) {
  const clean = theme === "light" ? "light" : "dark";
  AppStore.theme = clean;
  document.documentElement.setAttribute("data-theme", clean);

  const sidebarText = $("theme-text");
  if (sidebarText) sidebarText.textContent = clean === "light" ? "Switch to Dark" : "Switch to Light";
  const headerBtn = $("header-theme-btn");
  if (headerBtn) headerBtn.textContent = clean === "light" ? "Dark" : "Light";
}

export async function toggleTheme() {
  const next = AppStore.theme === "light" ? "dark" : "light";
  applyTheme(next);
  try {
    const settings = await SettingsManager.load();
    settings.preferences = { ...(settings.preferences || {}), theme: next };
    await SettingsManager.save(settings);
  } catch {
    // Non-fatal storage issue
  }
}

export function switchView(viewName) {
  const valid = ["chat", "registry", "dashboard", "benchmark"].includes(viewName) ? viewName : "chat";
  AppStore.activeView = valid;

  $$(".view-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `view-${valid}`);
  });
  $$(".sidebar-nav-item[data-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-view") === valid);
  });

  if (valid === "registry") {
    loadRegistryModels();
    checkProviderHealth();
  }
  if (valid === "dashboard") {
    loadDashboardStats();
    startDashboardAutoRefresh();
  } else {
    stopDashboardAutoRefresh();
  }
  if (valid === "benchmark") {
    loadBenchmarkMatrix();
  }
  announceSr(`Switched to ${valid} view`);
}

export async function checkEngineHealth() {
  const dot = $("engine-status-dot");
  const text = $("engine-status-text");
  const sideDot = $("sidebar-provider-dot");
  try {
    const data = await fetchHealth();
    const ok = Boolean(data && (data.status === "ok" || data.status === "healthy") && data.healthy !== false);
    const anyConnectedProvider = Object.values(data?.providers || {}).some(Boolean);
    const cachedSettings = SettingsManager.getCached();
    const hasAnyUserKey = Object.values(cachedSettings?.apiKeys || {}).some((k) => Boolean(String(k || "").trim()));
    AppStore.isDemoMode = data?.mode === "demo" || (!anyConnectedProvider && !hasAnyUserKey);
    AppStore.engineOnline = ok;
    if (dot) dot.className = `status-dot ${ok ? "ok" : "warn"}`;
    if (sideDot) sideDot.className = `status-dot ${ok ? "ok" : "warn"}`;
    if (text) text.textContent = !ok ? "Degraded" : (AppStore.isDemoMode ? "Demo mode" : "Live ready");
    refreshWelcomeDemoBanner();
    return data;
  } catch {
    AppStore.engineOnline = false;
    AppStore.isDemoMode = true;
    if (dot) dot.className = "status-dot err";
    if (sideDot) sideDot.className = "status-dot err";
    if (text) text.textContent = "Offline";
    refreshWelcomeDemoBanner();
    return null;
  }
}

function syncSessionUi() {
  const active = sessionManager.getActive();
  AppStore.activeSessionId = active?.id || null;
  clearAttachedDocs(false);
  updateActiveSessionHeader(active);
  renderSessionList();
  renderActiveSessionMessages(active);
  const turnCount = Math.floor((active?.messages?.length || 0) / 2);
  updateContextCounter(turnCount);
  resetPipelineRibbon();
}

export function handleStopGeneration() {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  setStreamingState(false);
}

export async function handleChatSubmission(queryArg = null, strategyArg = null, retryTarget = null) {
  const query = (queryArg ?? getComposerQuery()).trim();
  if (!query || AppStore.isStreaming) return;

  const strategy = strategyArg || getComposerStrategy() || "balanced";
  const active = sessionManager.getActive() || sessionManager.createSession();

  const isRetry = Boolean(
    retryTarget &&
    Number.isInteger(retryTarget.msgIndex) &&
    retryTarget.msgIndex >= 0 &&
    retryTarget.msgIndex < (active.messages?.length || 0)
  );

  const lastModelId = sessionManager.getLastModelId();
  const priorMessages = isRetry ? active.messages.slice(0, retryTarget.msgIndex) : (active.messages || []);
  const prevAssistantMsg = [...priorMessages].reverse().find((m) => m.role === "assistant");
  const prevMeta = prevAssistantMsg ? getTurnMeta(prevAssistantMsg) : null;
  const retryUserMsg = isRetry ? active.messages?.[Math.max(0, retryTarget.msgIndex - 1)] : null;
  const activeAttachments = isRetry
    ? (retryUserMsg?.meta?.attachments || [])
    : getAttachedDocs()
        .filter((d) => d && d.doc_id && !d.uploading)
        .map((d) => ({
          doc_id: d.doc_id,
          filename: d.filename,
          extension: d.extension,
          page_count: d.page_count,
          token_count: d.token_count,
          byte_size: d.byte_size,
        }));
  const attachedDocIds = activeAttachments.map((d) => d.doc_id).filter(Boolean);

  const history = isRetry
    ? active.messages
        .slice(0, Math.max(0, retryTarget.msgIndex - 1))
        .slice(-10)
        .map((m) => ({ role: m.role, content: m.content || "" }))
    : sessionManager.getRecentHistoryForAPI(10);

  let replaceEl = null;
  if (isRetry) {
    replaceEl = document.querySelector(`#chat-messages .assistant-turn-wrap[data-msg-index="${retryTarget.msgIndex}"]`);
  } else {
    const userIdx = active.messages.length;
    sessionManager.addMessage("user", query, activeAttachments.length ? { attachments: activeAttachments } : {});
    appendUserMessageToUI(query, userIdx, activeAttachments);
    renderSessionList();
    updateActiveSessionHeader(sessionManager.getActive());
    resetComposerInput();
    clearAttachedDocs(false);
  }
  hideRoutePreview();

  setStreamingState(true);
  updatePipelineToAnalyzing(query);
  const streamCard = createStreamingPlaceholder(prevMeta, { replaceEl });

  activeAbortController = new AbortController();

  const payload = {
    conversation_id: active?.id,
    query,
    history,
    strategy,
    deadline_ms: AppStore.deadlineMs || undefined,
    max_budget_usd: AppStore.maxBudgetUsd || undefined,
    session_last_model_id: lastModelId || undefined,
    ...(attachedDocIds.length ? { document_ids: attachedDocIds } : {}),
  };

  let finalizedData = null;

  try {
    await executeStreamingChat(payload, {
      signal: activeAbortController.signal,
      onAnalyzer(info) {
        updatePipelineAnalyzerResult(info);
        streamCard?.setAnalyzer(info);
      },
      onRouting(data) {
        const normalized = {
          ...(data || {}),
          selected_model: data?.target_model || data?.selected_model || data?.model || "",
          model_name: data?.target_name || data?.model_name || "",
          tier: data?.target_tier || data?.tier || "",
          switch_reason: data?.reason || data?.switch_reason || "",
        };
        updatePipelineRouting(normalized);
        streamCard?.setRouting(normalized);

        const currTierKey = normalizeTierKey(normalized.tier || normalized.selected_model);
        if (prevMeta?.tierKey && currTierKey && prevMeta.tierKey !== currTierKey) {
          announceSr(`Switched from ${formatTierBadge(prevMeta.tierKey)} to ${formatTierBadge(currTierKey)}`);
        }
      },
      onReasoningDelta(delta) {
        streamCard?.appendReasoning(delta);
      },
      onDelta(delta) {
        streamCard?.appendAnswer(delta);
      },
      onDone(data) {
        const hasRichFields = data && Object.keys(data).some((k) => k !== "done" && k !== "stream_completed");
        if (hasRichFields) {
          finalizedData = { ...(finalizedData || {}), ...data };
        } else if (!finalizedData) {
          finalizedData = data;
        }
      },
      onError(errMsg, err) {
        if (err instanceof Error) {
          throw err;
        }
        const error = new Error(errMsg);
        if (err && typeof err === "object") {
          Object.assign(error, err);
        }
        throw error;
      },
    });

    const acc = streamCard?.getAccumulated() || { answer: "", reasoning: "", reasoningMs: 0, routingMeta: null };
    const finalPayload = {
      ...(acc.routingMeta || {}),
      ...(finalizedData || {}),
    };
    const finalText = finalizedData?.response || finalizedData?.answer || acc.answer || "";
    const finalReasoning = acc.reasoning || "";
    const finalReasoningMs = acc.reasoningMs || 0;

    updatePipelineDone(finalPayload);

    const comparePrevious = isRetry ? (retryTarget.compareSnapshot || undefined) : undefined;
    let msgIdx;
    let assistantMsg;

    if (isRetry) {
      msgIdx = retryTarget.msgIndex;
      const updated = sessionManager.updateMessageAt(msgIdx, {
        content: finalText,
        reasoning: finalReasoning,
        reasoningMs: finalReasoningMs,
        comparePrevious,
        compareViewMode: "side",
        meta: {
          ...finalPayload,
          reasoning: finalReasoning,
          reasoningMs: finalReasoningMs,
          comparePrevious,
        },
      });
      assistantMsg = updated || {
        role: "assistant",
        content: finalText,
        reasoning: finalReasoning,
        reasoningMs: finalReasoningMs,
        meta: finalPayload,
        comparePrevious,
        compareViewMode: "side",
      };
    } else {
      msgIdx = sessionManager.getActive().messages.length;
      assistantMsg = {
        role: "assistant",
        content: finalText,
        reasoning: finalReasoning,
        reasoningMs: finalReasoningMs,
        meta: finalPayload,
      };
      sessionManager.addMessage("assistant", finalText, {
        ...finalPayload,
        reasoning: finalReasoning,
        reasoningMs: finalReasoningMs,
      });
    }

    streamCard?.finalize(assistantMsg, {
      msgIndex: msgIdx,
      prevMeta,
      userPromptForTurn: query,
    });

    const activeNow = sessionManager.getActive();
    updateContextCounter(Math.floor((activeNow?.messages?.length || 0) / 2));
    renderSessionList();
    announceSr("Response complete");
  } catch (err) {
    if (isRetry && retryTarget.prevMsg) {
      const restored = buildAssistantCardElement(retryTarget.prevMsg, {
        msgIndex: retryTarget.msgIndex,
        prevMeta,
        userPromptForTurn: query,
      });
      streamCard?.destroy(restored);
    } else {
      streamCard?.destroy();
    }

    if (err?.name === "AbortError") {
      showToast("Generation stopped", "info");
    } else {
      announceSr(`Error: ${humanizeError(err).title}`);
      appendErrorRecoveryCard(
        err,
        () => handleChatSubmission(query, strategy, retryTarget),
        () => handleChatSubmission(query, "fastest", retryTarget)
      );
    }
    resetPipelineRibbon();
  } finally {
    activeAbortController = null;
    setStreamingState(false);
  }
}

export async function initApp() {
  sessionManager = new SessionManager();
  AppStore.activeSessionId = sessionManager.activeSessionId;

  const settings = await SettingsManager.load();
  const prefs = settings.preferences || {};
  applyTheme(prefs.theme || "dark");
  AppStore.strategy = prefs.strategy || "balanced";
  AppStore.allowAutoFallback = prefs.allowAutoFallback !== false;

  setupRibbonToggle();
  setupSettingsModal(
    async () => {
      await loadRegistryModels();
      await checkProviderHealth();
    },
    checkEngineHealth
  );
  setupInspectorModal();

  const commandPalette = setupCommandPalette({
    sessionManager,
    onSwitchView: switchView,
    onSelectSession: (id) => {
      if (sessionManager.switchSession(id)) {
        switchView("chat");
        syncSessionUi();
      }
    },
    onNewChat: () => {
      sessionManager.createSession("New Conversation", true);
      switchView("chat");
      syncSessionUi();
    },
    onToggleTheme: toggleTheme,
    onSetStrategy: (strat) => {
      AppStore.strategy = strat;
      renderComposerModePills(strat);
      updateStrategyBadge(strat);
    },
    onOpenSettings: () => openSettingsModal(),
    onPreviewRoute: () => triggerImmediateRoutePreview(),
  });

  setupSidebarControls({
    sessionManager,
    onNewChat: () => {
      sessionManager.createSession("New Conversation", true);
      switchView("chat");
      syncSessionUi();
    },
    onSwitchSession: () => {
      switchView("chat");
      syncSessionUi();
    },
    onToggleTheme: toggleTheme,
    onOpenSettings: (triggerEl) => openSettingsModal(triggerEl),
    onOpenPalette: () => commandPalette.open(),
    onSwitchView: switchView,
    onStopGeneration: handleStopGeneration,
  });

  $("header-theme-btn")?.addEventListener("click", toggleTheme);

  configureChatCallbacks({
    onSelectStarter: (prompt) => {
      setComposerValue(prompt);
      handleChatSubmission(prompt, getComposerStrategy());
    },
    onOpenSettings: (triggerEl) => openSettingsModal(triggerEl),
    onOpenInspector: (reqId, triggerEl) => openInspectorModal(reqId, triggerEl),
    onRetryPrompt: (prompt, strategy, prevMsg, msgIdx) => {
      const prevMeta = prevMsg ? getTurnMeta(prevMsg) : null;
      const compareSnapshot = prevMsg ? {
        content: prevMsg.content || "",
        reasoning: prevMsg.reasoning || prevMeta?.reasoning || "",
        model: prevMeta?.selected_model || "",
        tier: prevMeta?.tierKey || "",
        cost: prevMeta?.total_cost_usd ?? prevMeta?.estimated_cost_usd ?? 0,
        latencyMs: prevMeta?.total_latency_ms ?? prevMeta?.latency_ms ?? 0,
      } : null;
      if (Number.isInteger(msgIdx) && msgIdx >= 0) {
        handleChatSubmission(prompt, strategy, { msgIndex: msgIdx, prevMsg, compareSnapshot });
      } else {
        handleChatSubmission(prompt, strategy);
      }
    },
    onEditBranch: (msgIndex, editedPrompt) => {
      sessionManager.branchFromMessage(msgIndex);
      syncSessionUi();
      handleChatSubmission(editedPrompt, getComposerStrategy());
    },
  });
  setupChatInteractions(sessionManager);

  setupComposer({
    onSubmit: (q, strat) => handleChatSubmission(q, strat),
    onStop: handleStopGeneration,
    onStrategyChange: async (strat) => {
      try {
        const s = await SettingsManager.load();
        s.preferences = { ...(s.preferences || {}), strategy: strat };
        await SettingsManager.save(s);
      } catch {}
    },
    onClearContext: () => {
      sessionManager.createSession("New Conversation", true);
      syncSessionUi();
      showToast("Started fresh context window", "info");
    },
    onInspectPreview: (previewData, query) => {
      openInspectorModal("preview", null, { ...previewData, query });
    },
    getLastModelId: () => sessionManager.getLastModelId(),
    getHistory: () => sessionManager.getRecentHistoryForAPI(10),
  });

  setupModelRegistryView();
  setupDashboardView({
    onInspectRequest: (id, triggerEl) => openInspectorModal(id, triggerEl),
  });
  setupBenchmarkView();

  // Cross-view deep links
  onAppEvent("navigate:registry", ({ tier, model, action } = {}) => {
    AppStore.focusedTier = tier || null;
    AppStore.focusedModelId = model || null;
    switchView("registry");
    if (action === "add_tier") {
      setTimeout(() => {
        const addBtn = document.querySelector(".add-tier-card");
        if (addBtn) addBtn.click();
      }, 120);
    }
  });

  onAppEvent("composer:prefill", ({ prompt, newChat, newSession, strategy } = {}) => {
    if (newChat || newSession) {
      sessionManager.createSession("New Conversation", true);
      syncSessionUi();
    }
    if (strategy) {
      AppStore.strategy = strategy;
      renderComposerModePills(strategy);
      updateStrategyBadge(strategy);
    }
    switchView("chat");
    if (prompt) setComposerValue(prompt);
    triggerImmediateRoutePreview();
  });

  // Initial hydration
  syncSessionUi();
  await checkEngineHealth();
  try {
    const tiersRes = await getTiers();
    if (tiersRes?.tiers) {
      if (typeof AppStore.setTiers === "function") {
        AppStore.setTiers(tiersRes.tiers);
      } else {
        AppStore.tiers = tiersRes.tiers;
      }
    }
  } catch (err) {
    console.warn("Initial tiers fetch skipped or failed:", err);
  }
  await loadRegistryModels();

  const refreshTiersAndModels = async () => {
    try {
      const tiersRes = await getTiers();
      if (tiersRes?.tiers) {
        if (typeof AppStore.setTiers === "function") {
          AppStore.setTiers(tiersRes.tiers);
        } else {
          AppStore.tiers = tiersRes.tiers;
        }
      }
    } catch {}
    try {
      await loadRegistryModels();
    } catch {}
  };

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      refreshTiersAndModels();
    }
  });
  window.addEventListener("focus", () => {
    refreshTiersAndModels();
  });
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => initApp());
  } else {
    initApp();
  }
}

subscribeStore("theme", ({ value }) => {
  document.documentElement.setAttribute("data-theme", value);
});
