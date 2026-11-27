/**
 * @file store.js
 * @description Reactive application state store (EventTarget + Proxy).
 * Eliminates ad-hoc global `window.*` mutations across ES modules.
 */

const initialState = {
  activeView: "chat",
  theme: "dark",
  strategy: "balanced",
  deadlineMs: null,
  maxBudgetUsd: null,
  allowAutoFallback: true,
  keyPersistence: "local",
  demoBannerDismissed: false,
  isDemoMode: false,
  tiers: [],
  models: [],
  providersHealth: [],
  benchmarkMatrix: null,
  benchmarkResults: null,
  activeSessionId: null,
  focusedTier: null,
  focusedModelId: null,
  focusedAuditTier: null,
  isStreaming: false,
  isUserScrolledUp: false,
  engineOnline: false,
  routePreview: null,
  attachedDocs: [],
};

const bus = new EventTarget();
const rawState = { ...initialState };

export const AppStore = new Proxy(rawState, {
  get(target, prop) {
    if (prop === "setTiers") {
      return (tiers) => {
        target.tiers = Array.isArray(tiers) ? tiers : [];
        bus.dispatchEvent(new CustomEvent("change:tiers", { detail: { key: "tiers", value: target.tiers, prev: undefined } }));
        bus.dispatchEvent(new CustomEvent("change", { detail: { key: "tiers", value: target.tiers, prev: undefined } }));
      };
    }
    return target[prop];
  },
  set(target, prop, value) {
    const prev = target[prop];
    if (prev === value) return true;
    target[prop] = value;
    bus.dispatchEvent(
      new CustomEvent(`change:${String(prop)}`, { detail: { key: prop, value, prev } })
    );
    bus.dispatchEvent(
      new CustomEvent("change", { detail: { key: prop, value, prev } })
    );
    return true;
  },
});

/**
 * Convenience helper to set tiers and notify listeners.
 * @param {Array<Object>} tiers
 */
export function setTiers(tiers) {
  AppStore.tiers = Array.isArray(tiers) ? tiers : [];
}

/**
 * Subscribe to a specific state property change or `"*"` for any change.
 * @param {string} keyOrWildcard
 * @param {(detail: { key: string, value: any, prev: any }) => void} handler
 * @returns {() => void} Unsubscribe callback
 */
export function subscribeStore(keyOrWildcard, handler) {
  const eventName = keyOrWildcard === "*" ? "change" : `change:${keyOrWildcard}`;
  const listener = (e) => handler(e.detail);
  bus.addEventListener(eventName, listener);
  return () => bus.removeEventListener(eventName, listener);
}

/**
 * Emit a typed UI coordination event (e.g. `"navigate:registry"`, `"composer:prefill"`).
 * @param {string} name
 * @param {any} [detail]
 */
export function emitAppEvent(name, detail = null) {
  bus.dispatchEvent(new CustomEvent(name, { detail }));
}

/**
 * Listen to a UI coordination event.
 * @param {string} name
 * @param {(detail: any) => void} handler
 * @returns {() => void}
 */
export function onAppEvent(name, handler) {
  const listener = (e) => handler(e.detail);
  bus.addEventListener(name, listener);
  return () => bus.removeEventListener(name, listener);
}

export default AppStore;
