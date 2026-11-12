/**
 * @file benchmark.js
 * @description Benchmark Lab — Matrix hydration, simulated evaluation runner,
 * workload filtering, CSV/JSON export, and prompt handoff to Chat.
 */

import { $, escapeHtml, formatLatency, formatMoney, formatTierBadge, normalizeTierKey, shortModelName, showToast } from "./utils.js";
import { AppStore, emitAppEvent } from "./store.js";
import { fetchBenchmarkMatrix, runBenchmark, fetchBenchmarkSources, syncBenchmarks } from "./api.js";
import { CANONICAL_FALLBACK_MODELS } from "./registry.js";

let _currentPreset = "all";
let _lastItems = [];

function filterByPreset(items, preset) {
  if (!Array.isArray(items)) return [];
  if (preset === "all") return items;
  if (preset === "code") {
    return items.filter((i) => /cod|sql|debug|tech|python|typescript|sort/i.test(`${i.task_type} ${i.query}`));
  }
  if (preset === "reasoning") {
    return items.filter((i) => /reason|math|proof|prove|arch|complex|high|design|distributed|compare|raft|paxos/i.test(`${i.task_type} ${i.complexity} ${i.query}`));
  }
  if (preset === "budget") {
    return items.filter((i) => /simple|low|general|factual|summary|fast|routine|capital|convert|http/i.test(`${i.task_type} ${i.complexity} ${i.query}`));
  }
  return items;
}

function lookupModelQuality(modelRef, fallbackTier = null) {
  const catalog = [
    ...(Array.isArray(AppStore.models) ? AppStore.models : []),
    ...(Array.isArray(AppStore.benchmarkMatrix?.matrix) ? AppStore.benchmarkMatrix.matrix : []),
    ...CANONICAL_FALLBACK_MODELS,
  ];
  const refShort = shortModelName(modelRef).toLowerCase();
  const exact = catalog.find((m) =>
    m.model_id === modelRef
    || m.id === modelRef
    || m.endpoint_model === modelRef
    || m.name === modelRef
    || shortModelName(m.endpoint_model || m.name || m.model_id || m.id).toLowerCase() === refShort
  );
  if (exact && (exact.quality_score != null || exact.quality != null)) {
    return Number(exact.quality_score ?? exact.quality);
  }
  const tierKey = normalizeTierKey(fallbackTier || modelRef);
  const byTier = catalog.find((m) => normalizeTierKey(m.tier) === tierKey && (m.quality_score != null || m.quality != null));
  return byTier ? Number(byTier.quality_score ?? byTier.quality) : null;
}

export function resolveStrongestBaselineTier() {
  const tiers = AppStore.tiers || [];
  if (tiers.length) {
    const sorted = [...tiers].sort((a, b) => Number(b.tier_order || 0) - Number(a.tier_order || 0));
    return sorted[0]?.tier_id || `tier_${sorted[0]?.tier_order}` || "tier_6";
  }
  const models = AppStore.models || [];
  if (models.length) {
    const sorted = [...models].sort((a, b) => Number(b.quality_score ?? b.quality ?? 0) - Number(a.quality_score ?? a.quality ?? 0));
    return sorted[0]?.tier ? normalizeTierKey(sorted[0].tier) : "tier_6";
  }
  return "tier_6";
}

function estimateQualityRetention(data) {
  if (data?.quality_retention_percent != null) {
    return Number(data.quality_retention_percent);
  }
  const items = Array.isArray(data?.items) ? data.items : [];
  if (!items.length) return null;
  const ratios = [];
  const baselineTier = resolveStrongestBaselineTier();
  for (const item of items) {
    const smartModel = item.smart_model || item.selected_model;
    if (item.smart_error || !smartModel || /smart router \(error\)/i.test(String(smartModel))) continue;
    const smartQ = lookupModelQuality(smartModel, item.tier || item.target_tier);
    const baseQ = lookupModelQuality(item.baseline1_model, baselineTier) ?? 0.97;
    if (smartQ != null && baseQ > 0) {
      ratios.push(Math.min(100, (smartQ / baseQ) * 100));
    }
  }
  if (!ratios.length) return null;
  return ratios.reduce((a, b) => a + b, 0) / ratios.length;
}

export function updateBenchmarkSummaryCards(data) {
  if (!data) return;
  const execMode = String(data.execution_mode || "demo").toLowerCase();
  const totalQueries = Number(data.total_queries ?? data.items?.length ?? 0);
  const qualityRetention = estimateQualityRetention(data);
  const savingsPct = Number(data.overall_cost_savings_percent ?? data.savings_percent ?? 0);
  const savedDollars = Number(data.total_cost_saved_usd ?? 0);
  const speedupPct = Number(data.overall_speedup_percent ?? 0);
  const smartCost = Number(data.smart_total_cost_usd ?? 0);
  const baselineCost = Number(data.baseline1_total_cost_usd ?? 0);
  const smartAvgLat = Number(data.smart_avg_latency_ms ?? 0);
  const baseAvgLat = Number(data.baseline1_avg_latency_ms ?? 0);

  if ($("bm-eval-mode")) {
    $("bm-eval-mode").textContent = execMode === "real" ? "Live API" : "Simulated";
  }
  if ($("bm-eval-sub")) {
    $("bm-eval-sub").textContent = `${totalQueries} ${totalQueries === 1 ? "scenario" : "scenarios"} · ${execMode === "real" ? "Real provider calls" : "Demo simulation"}`;
  }
  if ($("bm-quality-retention")) {
    $("bm-quality-retention").textContent = qualityRetention !== null ? `${qualityRetention.toFixed(1)}%` : "—";
  }
  if ($("bm-quality-sub")) {
    const baselineName = formatTierBadge(resolveStrongestBaselineTier());
    $("bm-quality-sub").textContent = qualityRetention !== null ? `Catalog score vs ${baselineName}` : "Comparative baseline unavailable";
  }
  if ($("bm-overall-savings")) $("bm-overall-savings").textContent = `${savingsPct.toFixed(1)}%`;
  if ($("bm-saved-dollars")) {
    $("bm-saved-dollars").textContent = `${formatMoney(savedDollars)} saved (${formatMoney(smartCost)} vs ${formatMoney(baselineCost)})`;
  }
  if ($("bm-overall-speedup")) {
    if (smartAvgLat > 0 && baseAvgLat > 0) {
      $("bm-overall-speedup").textContent = `${(baseAvgLat / smartAvgLat).toFixed(2)}x`;
    } else {
      $("bm-overall-speedup").textContent = speedupPct > 0 ? `+${speedupPct.toFixed(1)}%` : `${speedupPct.toFixed(1)}%`;
    }
  }
  if ($("bm-speedup-sub")) {
    $("bm-speedup-sub").textContent = smartAvgLat > 0 && baseAvgLat > 0
      ? `${speedupPct >= 0 ? "+" : ""}${speedupPct.toFixed(1)}% (${Math.round(smartAvgLat)} vs ${Math.round(baseAvgLat)} ms)`
      : "Average latency reduction";
  }
  if ($("bm-smart-cost")) $("bm-smart-cost").textContent = formatMoney(smartCost);
  if ($("bm-baseline-cost")) $("bm-baseline-cost").textContent = formatMoney(baselineCost);
  if ($("bm-preset-status")) {
    $("bm-preset-status").textContent = execMode === "real" ? "Live provider evaluation" : "Simulated comparative evaluation";
  }

  const takeaway = $("benchmark-takeaway");
  if (takeaway) {
    const qualPart = qualityRetention !== null ? ` at <strong>${qualityRetention.toFixed(1)}%</strong> estimated quality retention` : "";
    takeaway.innerHTML = `Adaptive routing reduced cost by <strong>${savingsPct.toFixed(1)}%</strong> (${escapeHtml(formatMoney(savedDollars))})${qualPart} while keeping high-complexity queries on specialized tiers.`;
  }
}

export function renderBenchmarkMatrix(items) {
  const tbody = $("benchmark-tbody");
  if (!tbody) return;
  _lastItems = Array.isArray(items) ? items : [];
  const visible = filterByPreset(_lastItems, _currentPreset);

  const csvBtn = $("export-bm-csv-btn");
  const jsonBtn = $("export-bm-json-btn");
  if (csvBtn) csvBtn.disabled = _lastItems.length === 0;
  if (jsonBtn) jsonBtn.disabled = _lastItems.length === 0;

  if (!visible.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No benchmark rows match this preset. Click Run Suite or choose All Scenarios.</td></tr>`;
    return;
  }

  tbody.innerHTML = visible.map((item) => {
    const query = item.query || item.prompt || "";
    const cat = item.task_type || item.category || "general";
    const complexity = item.complexity || "medium";
    const smartModel = item.smart_model || item.selected_model || "Adaptive Tier";
    const tierKey = normalizeTierKey(item.tier || item.target_tier || smartModel);
    const smartLat = formatLatency(item.smart_latency_ms ?? item.latency_ms);
    const baseLat = formatLatency(item.baseline1_latency_ms ?? item.baseline_latency_ms);
    const savedPct = Number(item.smart_savings_percent ?? item.savings_percent ?? 0);

    return `
      <tr>
        <td><button type="button" class="bm-query-btn" data-try-query="${escapeHtml(query)}" title="Run this prompt in Chat">${escapeHtml(query)}</button></td>
        <td><span class="badge">${escapeHtml(cat)}</span></td>
        <td>${escapeHtml(complexity)}</td>
        <td>
          <span class="tier-pill" data-tier="${escapeHtml(tierKey)}">${escapeHtml(formatTierBadge(tierKey))}</span>
          <span>${escapeHtml(shortModelName(smartModel))}</span>
        </td>
        <td class="num">${escapeHtml(smartLat)}</td>
        <td class="num">${escapeHtml(baseLat)}</td>
        <td class="num text-ok">${savedPct >= 0 ? `+${savedPct.toFixed(1)}%` : `${savedPct.toFixed(1)}%`}</td>
      </tr>`;
  }).join("");
}

export async function loadBenchmarkMatrix() {
  try {
    const data = await fetchBenchmarkMatrix();
    AppStore.benchmarkMatrix = data;
    const computedItems = AppStore.benchmarkResults?.items;
    if (Array.isArray(computedItems) && computedItems.length && !_lastItems.length) {
      renderBenchmarkMatrix(computedItems);
    }
  } catch {
    // Non-fatal if user hasn't run suite yet
  }
}

const PRESET_QUERIES = {
  all: [
    "What does HTTP 304 Not Modified mean?",
    "Write a Python binary search function with edge-case tests",
    "Prove why comparison-based sorting requires at least O(n log n) comparisons",
  ],
  code: [
    "Write a Python LRU cache using OrderedDict with O(1) operations",
    "Write a SQL query to find duplicate email rows and keep the lowest id",
    "Implement debouncing in vanilla JavaScript with TypeScript types",
  ],
  reasoning: [
    "Prove why comparison-based sorting requires at least O(n log n) comparisons",
    "Design a multi-region distributed rate limiter and analyze failure modes",
    "Compare Raft and Paxos leader election under network partitions",
  ],
  budget: [
    "What is the capital of France?",
    "Convert 72 Fahrenheit to Celsius",
    "What does HTTP 304 Not Modified mean?",
  ],
};

export async function runBenchmarkSuite() {
  const btn = $("run-benchmark-btn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Running...";
  }
  try {
    const queries = PRESET_QUERIES[_currentPreset] || PRESET_QUERIES.all;
    const data = await runBenchmark({ queries });
    AppStore.benchmarkResults = data;
    updateBenchmarkSummaryCards(data);
    renderBenchmarkMatrix(data?.items || data?.results || []);
    showToast("Benchmark suite complete", "success");
    return data;
  } catch (err) {
    showToast(err?.message || "Benchmark run failed", "error");
    return null;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Run Suite";
    }
  }
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export async function refreshBenchmarkAttribution() {
  try {
    const res = await fetchBenchmarkSources();
    renderBenchmarkAttribution(res);
  } catch {
    renderBenchmarkAttribution(null);
  }
}

export function renderBenchmarkAttribution(data) {
  const countEl = $("bm-sources-count");
  const timeEl = $("bm-last-sync-time");
  if (!countEl) return;

  if (!data) {
    countEl.textContent = "Offline / default priors";
    return;
  }

  const sources = data.sources || data.feeds || {};
  const activeCount = Object.keys(sources).length;
  const totalBenchmarks = data.total_benchmarks ?? data.benchmark_count ?? data.benchmarks_count ?? 0;
  countEl.textContent = `${activeCount} feeds active (${totalBenchmarks} verified scores)`;

  if (timeEl) {
    const lastSync = data.last_sync || data.timestamp || "recent";
    timeEl.textContent = `Last sync: ${lastSync}`;
  }
}

let _wired = false;
export function setupBenchmarkView() {
  if (_wired || typeof document === "undefined") return;
  _wired = true;

  refreshBenchmarkAttribution();

  $("bm-sync-sources-btn")?.addEventListener("click", async () => {
    const btn = $("bm-sync-sources-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Syncing...";
    }
    try {
      await syncBenchmarks();
      showToast("External benchmark feeds synchronized", "success");
      await refreshBenchmarkAttribution();
    } catch (err) {
      showToast(err?.message || "Benchmark sync cooldown active", "warn");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Sync Feeds";
      }
    }
  });

  $("run-benchmark-btn")?.addEventListener("click", (e) => {
    e.preventDefault();
    runBenchmarkSuite();
  });

  $("view-benchmark")?.addEventListener("click", (e) => {
    const presetBtn = e.target.closest(".preset-pill[data-preset]");
    if (presetBtn) {
      _currentPreset = presetBtn.getAttribute("data-preset") || "all";
      document.querySelectorAll(".preset-pill[data-preset]").forEach((p) => p.classList.remove("active"));
      presetBtn.classList.add("active");
      renderBenchmarkMatrix(_lastItems);
      return;
    }

    const qBtn = e.target.closest("[data-try-query]");
    if (qBtn) {
      const prompt = qBtn.getAttribute("data-try-query");
      if (prompt) emitAppEvent("composer:prefill", { prompt });
    }
  });

  $("export-bm-json-btn")?.addEventListener("click", () => {
    const payload = AppStore.benchmarkResults || { items: _lastItems };
    downloadBlob("contextroute-benchmark.json", JSON.stringify(payload, null, 2), "application/json");
    showToast("Exported benchmark JSON", "success");
  });

  $("export-bm-csv-btn")?.addEventListener("click", () => {
    if (!_lastItems.length) return;
    const cols = ["query", "task_type", "complexity", "smart_model", "smart_cost_usd", "smart_latency_ms", "baseline1_cost_usd", "baseline1_latency_ms", "smart_savings_percent"];
    const escapeCsv = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [cols.join(","), ..._lastItems.map((r) => cols.map((c) => escapeCsv(r[c])).join(","))];
    downloadBlob("contextroute-benchmark.csv", lines.join("\n"), "text/csv;charset=utf-8");
    showToast("Exported benchmark CSV", "success");
  });
}
