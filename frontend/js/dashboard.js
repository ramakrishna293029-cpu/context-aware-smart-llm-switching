/**
 * @file dashboard.js
 * @description Savings & Health Dashboard — Real-time savings, p50/p95 latency + TTFT,
 * clickable tier distribution filtering, bandit arms, and audit trail actions.
 */

import {
  $,
  escapeHtml,
  formatLatency,
  formatMoney,
  formatTierBadge,
  normalizeTierKey,
  shortModelName,
  showToast,
} from "./utils.js";
import { AppStore, emitAppEvent, subscribeStore } from "./store.js";
import { fetchHistory, fetchStats } from "./api.js";
import { formatTierDisplay } from "./topology.js";

let _refreshTimer = null;
let _isLoading = false;
let _cachedHistory = [];
let _cachedTierDist = [];
let _onInspectCb = null;

function percentile(sortedNums, p) {
  if (!sortedNums.length) return 0;
  const idx = Math.max(0, Math.min(sortedNums.length - 1, Math.ceil(sortedNums.length * p) - 1));
  return sortedNums[idx];
}

function resolveTierFromCatalog(modelRef) {
  if (!modelRef) return null;
  const list = Array.isArray(AppStore.models) ? AppStore.models : [];
  const match = list.find(
    (m) => m.model_id === modelRef || m.endpoint_model === modelRef || m.id === modelRef
  );
  return match?.tier ? normalizeTierKey(match.tier) : null;
}

function resolveHistoryRowTier(r) {
  if (!r || typeof r !== "object") return "tier_1";
  if (r.target_tier || r.tier) return normalizeTierKey(r.target_tier || r.tier);
  if (r.escalated_tier && (r.escalation_used || r.escalated)) return normalizeTierKey(r.escalated_tier);
  const catalogTier = resolveTierFromCatalog(r.selected_model);
  if (catalogTier) return catalogTier;
  if (r.required_capability) return normalizeTierKey(r.required_capability);
  return normalizeTierKey(r.selected_model);
}

export function renderBarChart(containerId, items, { clickableTier = false } = {}) {
  const container = $(containerId);
  if (!container) return;

  const entries = Array.isArray(items)
    ? items
    : Object.entries(items || {}).map(([name, count]) => ({ name, count }));

  if (!entries.length) {
    container.innerHTML = `<div class="empty-cell">No distribution data yet</div>`;
    return;
  }

  const maxCount = Math.max(1, ...entries.map((d) => Number(d.count ?? d.value ?? 0)));
  const activeFilter = AppStore.focusedAuditTier ? normalizeTierKey(AppStore.focusedAuditTier) : null;

  container.innerHTML = entries.map((d, idx) => {
    const rawLabel = d.name || d.label || d.tier || "tier_1";
    const count = Number(d.count ?? d.value ?? 0);
    const ratio = Math.max(0.04, Math.min(1, count / maxCount));
    const tierKey = normalizeTierKey(rawLabel);
    const isFiltered = clickableTier && activeFilter === tierKey;
    const label = clickableTier ? formatTierBadge(tierKey) : rawLabel;
    const hueClass = clickableTier ? ` tier-hue-${idx % 8}` : "";
    return `
      <button type="button" class="bar-row${isFiltered ? " is-filtered" : ""}" ${clickableTier ? `data-filter-tier="${escapeHtml(tierKey)}"` : ""}>
        <span class="bar-label" title="${escapeHtml(rawLabel)}">${escapeHtml(label)}</span>
        <div class="meter-track"><div class="meter-bar${hueClass}" data-meter-val="${ratio.toFixed(3)}"></div></div>
        <span class="bar-val">${count.toLocaleString()}</span>
      </button>`;
  }).join("");

  container.querySelectorAll("[data-meter-val]").forEach((bar) => {
    bar.style.setProperty("--meter-scale", bar.getAttribute("data-meter-val") || "0");
  });
}

export function renderHistoryTable(requests) {
  const tbody = $("history-tbody");
  if (!tbody) return;
  const list = Array.isArray(requests) ? requests : [];
  const tierFilter = AppStore.focusedAuditTier ? normalizeTierKey(AppStore.focusedAuditTier) : null;

  const filterPill = $("dashboard-filter-pill");
  const filterLabel = $("dashboard-filter-label");
  if (filterPill && filterLabel) {
    filterPill.classList.toggle("hidden", !tierFilter);
    if (tierFilter) filterLabel.textContent = `Filtered: ${formatTierBadge(tierFilter)}`;
  }

  const rows = tierFilter
    ? list.filter((r) => resolveHistoryRowTier(r) === tierFilter)
    : list;

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">${tierFilter ? "No requests in this tier yet." : "No recorded requests yet."}</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((r) => {
    const reqId = r.id != null ? r.id : "";
    const rawTime = String(r.timestamp || "");
    const timeLabel = rawTime.includes(" ") ? rawTime.split(" ")[1] : (rawTime || "—");
    const query = r.query || "";
    const task = r.task_type || "general";
    const tierKey = resolveHistoryRowTier(r);
    const model = shortModelName(r.selected_model || "unknown");
    const latency = Math.round(Number(r.total_latency_ms || r.latency_ms) || 0);
    const cost = Number(r.total_cost_usd ?? r.estimated_cost_usd ?? r.estimated_cost ?? 0);
    const baseline = Number(r.baseline_cost_usd ?? r.baseline_cost ?? 0);
    const savingsUsdRow = r.savings_usd != null ? Number(r.savings_usd) : (baseline > 0 ? Math.max(0, baseline - cost) : null);
    let savedPctRow = r.savings_percent != null ? Number(r.savings_percent) : null;
    if (savedPctRow === null && baseline > 0) {
      savedPctRow = Math.max(0, ((baseline - cost) / baseline) * 100);
    } else if (savedPctRow === null && savingsUsdRow !== null && (cost + savingsUsdRow) > 0) {
      savedPctRow = Math.max(0, (savingsUsdRow / (cost + savingsUsdRow)) * 100);
    }
    const costCellHtml = savedPctRow !== null && Number.isFinite(savedPctRow)
      ? `${escapeHtml(formatMoney(cost))} · Saved ${Math.round(savedPctRow)}%`
      : escapeHtml(formatMoney(cost));
    const ok = r.success !== false;

    let outcomeLabel = ok ? "OK" : "Error";
    let outcomeCls = ok ? "ok" : "err";
    if (r.escalation_used || r.escalated) {
      outcomeLabel = "Escalated";
      outcomeCls = "warn";
    } else if (r.fallback_used) {
      outcomeLabel = "Fallback";
      outcomeCls = "warn";
    }

    return `
      <tr>
        <td class="mono">${escapeHtml(timeLabel)}</td>
        <td class="history-query-cell" title="${escapeHtml(query)}">${escapeHtml(query)}</td>
        <td><span class="badge">${escapeHtml(task)}</span></td>
        <td>
          <span class="tier-pill" data-tier="${escapeHtml(tierKey)}">${escapeHtml(formatTierBadge(tierKey))}</span>
          <span>${escapeHtml(model)}</span>
        </td>
        <td><span class="status-badge ${outcomeCls}">${escapeHtml(outcomeLabel)}</span></td>
        <td class="num">${latency > 0 ? `${latency} ms` : "—"}</td>
        <td class="num">${costCellHtml}</td>
        <td class="text-right">
          <div class="history-row-actions">
            ${reqId !== "" ? `<button type="button" class="btn-secondary btn-sm" data-inspect-req="${escapeHtml(reqId)}">Trace</button>` : ""}
            <button type="button" class="btn-ghost btn-sm" data-open-prompt="${escapeHtml(query)}">Open in chat</button>
          </div>
        </td>
      </tr>`;
  }).join("");
}

export async function loadDashboardStats() {
  if (_isLoading) return;
  _isLoading = true;
  try {
    const [statsData, historyData] = await Promise.all([
      fetchStats(),
      fetchHistory(30).catch(() => []),
    ]);

    const s = statsData || {};
    const hist = Array.isArray(historyData) ? historyData : (historyData?.requests || historyData?.items || []);
    _cachedHistory = hist;

    const totalReq = Number(s.total_requests) || 0;
    const successRate = ((Number(s.success_rate) || 0) * 100).toFixed(1);
    const savingsUsd = Number(s.estimated_savings_usd ?? s.savings_usd ?? 0);
    const savingsPct = Number(s.savings_percent || 0);
    const totalCost = Number(s.total_cost_usd || 0);
    const baselineCost = Number(s.baseline_cost_usd || 0);

    if ($("stat-total-requests")) $("stat-total-requests").textContent = totalReq.toLocaleString();
    if ($("stat-success-rate")) $("stat-success-rate").textContent = totalReq > 0 ? `${successRate}% success rate` : "No requests yet";
    if ($("stat-savings-usd")) $("stat-savings-usd").textContent = formatMoney(savingsUsd);
    if ($("stat-savings-pct")) $("stat-savings-pct").textContent = `${savingsPct.toFixed(1)}% saved vs Frontier`;

    // Compute p50 / p95 / TTFT honestly from history samples (never fabricate p95 when empty)
    const lats = hist.map((r) => Number(r.total_latency_ms || r.latency_ms)).filter((n) => Number.isFinite(n) && n > 0).sort((a, b) => a - b);
    const ttfts = hist.map((r) => Number(r.ttft_ms)).filter((n) => Number.isFinite(n) && n > 0).sort((a, b) => a - b);
    const avgLat = Math.round(Number(s.average_total_latency_ms || s.average_latency_ms || 0));
    const analyzerLat = Math.round(Number(s.average_analyzer_latency_ms || 0));
    const p50 = lats.length ? Math.round(percentile(lats, 0.5)) : null;
    const p95 = lats.length ? Math.round(percentile(lats, 0.95)) : null;
    const avgTtft = ttfts.length ? Math.round(ttfts.reduce((a, b) => a + b, 0) / ttfts.length) : null;

    const p50Text = p50 !== null ? `p50 ${formatLatency(p50)}` : (avgLat > 0 ? `Avg ${formatLatency(avgLat)}` : "—");
    const p95Text = p95 !== null
      ? `p95 ${formatLatency(p95)}${avgTtft ? ` · TTFT ${formatLatency(avgTtft)}` : ""}`
      : (totalReq > 0 && analyzerLat > 0 ? `Classifier ${formatLatency(analyzerLat)}` : "No latency samples yet");

    if ($("stat-avg-latency")) $("stat-avg-latency").textContent = p50Text;
    if ($("dash-avg-latency")) $("dash-avg-latency").textContent = p50Text;
    if ($("stat-analyzer-latency")) $("stat-analyzer-latency").textContent = p95Text;
    if ($("dash-p95-latency")) $("dash-p95-latency").textContent = p95 !== null ? `p95 ${formatLatency(p95)}` : "—";
    if ($("dash-ttft-detail")) $("dash-ttft-detail").textContent = avgTtft ? `TTFT ${formatLatency(avgTtft)}` : p95Text;

    if ($("stat-total-cost")) $("stat-total-cost").textContent = formatMoney(totalCost);
    if ($("stat-baseline-cost")) $("stat-baseline-cost").textContent = `Baseline ${formatMoney(baselineCost)}`;
    if ($("stat-total-tokens")) $("stat-total-tokens").textContent = `${(Number(s.total_tokens) || 0).toLocaleString()} tokens`;

    const fallbacks = Number(s.fallback_count || s.fallbacks || 0);
    const escalations = Number(s.escalation_count || s.escalations || 0);
    if ($("stat-fallbacks")) $("stat-fallbacks").textContent = `${fallbacks} fallbacks`;
    if ($("stat-escalations-sub")) $("stat-escalations-sub").textContent = `${escalations} escalations`;

    const banner = $("dashboard-outcome-banner");
    if (banner) {
      if (totalReq > 0) {
        const latPhrase = p50 !== null
          ? ` with <strong>${escapeHtml(formatLatency(p50))}</strong> median latency${p95 !== null ? ` (p95 ${escapeHtml(formatLatency(p95))})` : ""}`
          : (avgLat > 0 ? ` with <strong>${escapeHtml(formatLatency(avgLat))}</strong> average latency` : "");
        banner.innerHTML = `<span>Across <strong>${totalReq}</strong> routed prompts, ContextRoute saved <strong>${escapeHtml(formatMoney(savingsUsd))}</strong> (${savingsPct.toFixed(1)}%)${latPhrase}.</span>`;
      } else {
        banner.innerHTML = `<span>Run your first prompt in Chat to measure real routing savings and p50/p95 latencies.</span>`;
      }
    }

    _cachedTierDist = s.tier_distribution || [];
    renderBarChart("chart-tier-dist", _cachedTierDist, { clickableTier: true });
    renderBarChart("chart-model-dist", s.model_distribution || []);
    renderBarChart("chart-task-dist", s.task_distribution || []);
    renderBarChart("chart-complexity-dist", s.complexity_distribution || []);

    const banditBody = $("bandit-arms-tbody");
    if (banditBody) {
      const arms = s.bandit_arms || s.bandit?.arms || {};
      const entries = Object.entries(arms);
      if (!entries.length) {
        banditBody.innerHTML = `<tr><td colspan="5" class="empty-cell">Submit feedback or run prompts to train LinUCB rewards</td></tr>`;
      } else {
        banditBody.innerHTML = entries.map(([armId, arm]) => {
          const pulls = Number(arm.pull_count || 0);
          const mean = arm.mean_reward != null ? Number(arm.mean_reward).toFixed(3) : "0.000";
          const mid = arm.model_id || armId;
          const tierKey = normalizeTierKey(arm.tier || resolveTierFromCatalog(mid) || mid);
          return `
            <tr>
              <td><span class="registry-model-name">${escapeHtml(shortModelName(mid))}</span></td>
              <td><span class="tier-pill" data-tier="${escapeHtml(tierKey)}">${escapeHtml(formatTierBadge(tierKey))}</span></td>
              <td class="num">${pulls}</td>
              <td class="num">${mean}</td>
              <td class="num">${pulls > 0 ? "Active" : "Warming up"}</td>
            </tr>`;
        }).join("");
      }
    }

    renderHistoryTable(hist);
  } catch (err) {
    console.warn("[dashboard] Failed to load stats:", err);
  } finally {
    _isLoading = false;
  }
}

export function startDashboardAutoRefresh() {
  stopDashboardAutoRefresh();
  _refreshTimer = setInterval(() => {
    if (document.visibilityState === "visible" && AppStore.activeView === "dashboard") {
      loadDashboardStats();
    }
  }, 10000);
}

export function stopDashboardAutoRefresh() {
  if (_refreshTimer) {
    clearInterval(_refreshTimer);
    _refreshTimer = null;
  }
}

let _wired = false;
export function setupDashboardView({ onInspectRequest } = {}) {
  if (onInspectRequest) _onInspectCb = onInspectRequest;
  if (_wired || typeof document === "undefined") return;
  _wired = true;

  $("refresh-dashboard-btn")?.addEventListener("click", async () => {
    await loadDashboardStats();
    showToast("Metrics refreshed", "info");
  });

  $("dashboard-clear-filter-btn")?.addEventListener("click", () => {
    AppStore.focusedAuditTier = null;
    renderHistoryTable(_cachedHistory);
  });

  $("chart-tier-dist")?.addEventListener("click", (e) => {
    const row = e.target.closest("[data-filter-tier]");
    if (!row) return;
    const tier = row.getAttribute("data-filter-tier");
    AppStore.focusedAuditTier = AppStore.focusedAuditTier === tier ? null : tier;
    renderHistoryTable(_cachedHistory);
  });

  $("history-tbody")?.addEventListener("click", (e) => {
    const traceBtn = e.target.closest("[data-inspect-req]");
    if (traceBtn) {
      const id = traceBtn.getAttribute("data-inspect-req");
      if (id) _onInspectCb?.(id, traceBtn);
      return;
    }
    const openBtn = e.target.closest("[data-open-prompt]");
    if (openBtn) {
      const prompt = openBtn.getAttribute("data-open-prompt");
      if (prompt) emitAppEvent("composer:prefill", { prompt });
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && AppStore.activeView === "dashboard") {
      loadDashboardStats();
    }
  });

  subscribeStore("focusedAuditTier", () => {
    renderBarChart("chart-tier-dist", _cachedTierDist, { clickableTier: true });
  });
}

export { formatTierDisplay };
