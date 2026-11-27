/**
 * @file api.js
 * @description Typed API client wrapping `apiFetch` and `SettingsManager.getHeaders()`.
 */

import { SettingsManager, apiFetch } from "./storage.js";

async function requestJson(url, options = {}) {
  const res = await apiFetch(url, options);
  let data = null;
  const text = await res.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    const rawDetail = data?.detail;
    let msg = `Request failed (${res.status})`;
    if (typeof rawDetail === "string" && rawDetail.trim()) {
      msg = rawDetail;
    } else if (Array.isArray(rawDetail) && rawDetail.length > 0) {
      msg = rawDetail.map((d) => d?.msg || JSON.stringify(d)).join("; ");
    } else if (rawDetail && typeof rawDetail === "object") {
      msg = rawDetail.message || rawDetail.error || JSON.stringify(rawDetail);
    } else if (typeof data?.message === "string" && data.message.trim()) {
      msg = data.message;
    }
    const err = new Error(msg);
    err.status = res.status;
    err.payload = data;
    err.eligibility = (rawDetail && typeof rawDetail === "object" ? rawDetail.eligibility : null)
      || data?.eligibility
      || null;
    throw err;
  }
  return data;
}

export function fetchHealth() {
  return requestJson("/health");
}

export function fetchModels() {
  return requestJson("/api/models");
}

export function fetchProvidersHealth() {
  return requestJson("/api/providers/health");
}

export function testProviderConnection(provider, body = null, options = {}) {
  let payload = body;
  if (!payload && String(provider).toLowerCase().trim() === "custom") {
    const cached = SettingsManager.getCached();
    const base_url = (cached?.customEndpoints?.custom || "").trim();
    const api_key = (cached?.apiKeys?.custom || "").trim();
    const model = (cached?.providerModels?.custom || "").trim();
    if (base_url || api_key || model) {
      payload = {
        provider: "custom",
        ...(base_url ? { base_url } : {}),
        ...(api_key ? { api_key } : {}),
        ...(model ? { model } : {}),
      };
    }
  }
  return requestJson(`/api/providers/test/${encodeURIComponent(provider)}`, {
    ...options,
    method: "POST",
    body: payload ? JSON.stringify(payload) : undefined,
  });
}

export function fetchRoutePreview(payload, signal = null) {
  const strategy = payload?.strategy || "balanced";
  return requestJson(`/api/route/preview?strategy=${encodeURIComponent(strategy)}`, {
    method: "POST",
    body: JSON.stringify(payload || {}),
    signal: signal || undefined,
  });
}

export function fetchStats() {
  return requestJson("/api/stats");
}

export function fetchHistory(limit = 30) {
  return requestJson(`/api/history?limit=${encodeURIComponent(limit)}`);
}

export function fetchRequestTrace(requestId) {
  return requestJson(`/api/requests/${encodeURIComponent(requestId)}`);
}

export function submitFeedback(payload) {
  return requestJson("/api/feedback", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchBenchmarkMatrix() {
  return requestJson("/api/benchmark/matrix");
}

export function runBenchmark(payload = null) {
  return requestJson("/api/benchmark/run", {
    method: "POST",
    body: JSON.stringify(payload || {}),
  });
}

export function getTiers() {
  return requestJson("/api/tiers");
}

export function addTier(data = {}) {
  const payload = {
    provider: data.provider || "gemini",
    endpoint_model: data.endpoint_model || "gemini-3.5-flash-lite",
    ...data,
  };
  return requestJson("/api/tiers", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function assignTierModel(tierId, data = {}) {
  return requestJson(`/api/tiers/${encodeURIComponent(tierId)}`, {
    method: "PUT",
    body: JSON.stringify(data),
  });
}

export function deleteTier(tierId) {
  return requestJson(`/api/tiers/${encodeURIComponent(tierId)}`, {
    method: "DELETE",
  });
}

export function restoreTier(tierId) {
  return requestJson(`/api/tiers/${encodeURIComponent(tierId)}/restore`, {
    method: "POST",
  });
}

export function reorderTiers(tierIds = []) {
  return requestJson("/api/tiers/reorder", {
    method: "POST",
    body: JSON.stringify({ ordered_tier_ids: tierIds }),
  });
}

export function autoOptimizeTiers(payload = {}) {
  return requestJson("/api/tiers/auto-optimize", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchOpenRouterModels(params = {}, signal = null) {
  const query = new URLSearchParams();
  if (params.search) query.set("search", params.search);
  if (params.limit) query.set("limit", String(params.limit));
  const qs = query.toString();
  const options = {};
  if (signal) options.signal = signal;
  return requestJson(`/api/openrouter/models${qs ? `?${qs}` : ""}`, options);
}

export function syncOpenRouterCatalog() {
  return requestJson("/api/openrouter/sync", {
    method: "POST",
  });
}

export function fetchOpenRouterCredits() {
  return requestJson("/api/openrouter/credits");
}

export function syncBenchmarks() {
  return requestJson("/api/benchmarks/sync", {
    method: "POST",
  });
}

export function fetchBenchmarkSources() {
  return requestJson("/api/benchmarks/sources");
}

export function uploadDocuments(files) {
  const fd = new FormData();
  for (const f of Array.from(files || [])) {
    fd.append("files", f);
  }
  return requestJson("/api/documents", {
    method: "POST",
    body: fd,
  });
}

export function listDocuments() {
  return requestJson("/api/documents");
}

export function deleteDocument(docId) {
  return requestJson(`/api/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
}

export { apiFetch };
