/**
 * @file components/command-palette.js
 * @description Cmd/Ctrl+K Command Palette built on accessible native <dialog> + combobox semantics.
 */

import { $, escapeHtml, showToast } from "../utils.js";
import { createDialogController } from "./dialog.js";

export function setupCommandPalette({
  sessionManager,
  onSwitchView,
  onSelectSession,
  onNewChat,
  onToggleTheme,
  onSetStrategy,
  onOpenSettings,
  onPreviewRoute,
  onRunBenchmark,
  onClearChats,
}) {
  const dialog = $("command-palette-dialog");
  const input = $("command-palette-input");
  const listEl = $("command-palette-list");
  if (!dialog || !input || !listEl) {
    return { open: () => {}, close: () => {} };
  }

  let items = [];
  let selectedIndex = 0;

  input.setAttribute("aria-expanded", String(Boolean(dialog.open)));

  const ctrl = createDialogController(dialog, {
    onOpen() {
      input.setAttribute("aria-expanded", "true");
      input.value = "";
      selectedIndex = 0;
      render("");
      requestAnimationFrame(() => input.focus());
    },
    onClose() {
      input.setAttribute("aria-expanded", "false");
    },
  });

  function buildCatalog() {
    const base = [
      { id: "view-chat", group: "Navigate", label: "Go to Chat", meta: "View", run: () => onSwitchView?.("chat") },
      { id: "view-registry", group: "Navigate", label: "Go to Models", meta: "View", run: () => onSwitchView?.("registry") },
      { id: "view-dashboard", group: "Navigate", label: "Go to Savings & Health", meta: "View", run: () => onSwitchView?.("dashboard") },
      { id: "view-benchmark", group: "Navigate", label: "Go to Benchmark Lab", meta: "View", run: () => onSwitchView?.("benchmark") },
      { id: "act-new", group: "Actions", label: "New conversation", meta: "Cmd/Ctrl+N", run: () => onNewChat?.() },
      { id: "act-theme", group: "Actions", label: "Toggle Dark / Light theme", meta: "Theme", run: () => onToggleTheme?.() },
      { id: "act-settings", group: "Actions", label: "Open Provider Keys & Settings", meta: "Cmd/Ctrl+,", run: () => onOpenSettings?.() },
      { id: "act-preview", group: "Actions", label: "Preview next route for draft", meta: "Route Check", run: () => onPreviewRoute?.() },
      {
        id: "act-run-benchmark",
        group: "Actions",
        label: "Run Benchmark Suite",
        meta: "Benchmark",
        run: () => {
          if (typeof onRunBenchmark === "function") {
            onRunBenchmark();
          } else {
            onSwitchView?.("benchmark");
            $("run-benchmark-btn")?.click();
          }
        },
      },
      {
        id: "act-clear-chats",
        group: "Actions",
        label: "Clear chats",
        meta: "Sessions",
        run: () => {
          if (typeof onClearChats === "function") {
            onClearChats();
          } else if (sessionManager) {
            const snapshot = JSON.parse(JSON.stringify(sessionManager.getAll() || []));
            const prevId = sessionManager.activeSessionId;
            sessionManager.clearAll();
            onSelectSession?.(sessionManager.activeSessionId);
            showToast("Cleared all conversations", "info", {
              actionLabel: "Undo",
              onAction: () => {
                sessionManager.restoreAllSessions(snapshot, prevId);
                onSelectSession?.(prevId);
              },
            });
          } else {
            $("clear-all-sessions-btn")?.click();
          }
        },
      },
      { id: "strat-bal", group: "Routing Strategy", label: "Switch strategy to Balanced", meta: "Balanced", run: () => onSetStrategy?.("balanced") },
      { id: "strat-cost", group: "Routing Strategy", label: "Switch strategy to Lowest Cost", meta: "Lowest Cost", run: () => onSetStrategy?.("lowest_cost") },
      { id: "strat-fast", group: "Routing Strategy", label: "Switch strategy to Fastest", meta: "Fastest", run: () => onSetStrategy?.("fastest") },
      { id: "strat-qual", group: "Routing Strategy", label: "Switch strategy to Best Quality", meta: "Best Quality", run: () => onSetStrategy?.("highest_quality") },
    ];

    const sessions = sessionManager?.getAll?.() || [];
    for (const s of sessions.slice(0, 12)) {
      base.push({
        id: `sess-${s.id}`,
        group: "Conversations",
        label: s.title || "Untitled conversation",
        meta: `${s.messages?.length || 0} msgs`,
        run: () => onSelectSession?.(s.id),
      });
    }
    return base;
  }

  function render(query) {
    const q = (query || "").trim().toLowerCase();
    const all = buildCatalog();
    items = q
      ? all.filter((it) => it.label.toLowerCase().includes(q) || it.group.toLowerCase().includes(q))
      : all;

    if (selectedIndex >= items.length) selectedIndex = 0;

    if (!items.length) {
      listEl.innerHTML = `<div class="empty-cell">No matching commands or conversations</div>`;
      input.removeAttribute("aria-activedescendant");
      return;
    }

    let html = "";
    let lastGroup = null;
    items.forEach((it, idx) => {
      if (it.group !== lastGroup) {
        lastGroup = it.group;
        html += `<div class="command-group-label">${escapeHtml(it.group)}</div>`;
      }
      const isSelected = idx === selectedIndex;
      const optionId = `cmd-opt-${idx}`;
      html += `<button type="button" role="option" id="${optionId}" class="command-item${isSelected ? " is-selected" : ""}" aria-selected="${isSelected}" data-cmd-idx="${idx}">
        <span>${escapeHtml(it.label)}</span>
        <span class="command-item-meta">${escapeHtml(it.meta)}</span>
      </button>`;
    });
    listEl.innerHTML = html;
    input.setAttribute("aria-activedescendant", `cmd-opt-${selectedIndex}`);
  }

  function runSelected() {
    const chosen = items[selectedIndex];
    if (!chosen) return;
    ctrl.close();
    chosen.run?.();
  }

  input.addEventListener("input", () => {
    selectedIndex = 0;
    render(input.value);
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (items.length) {
        selectedIndex = (selectedIndex + 1) % items.length;
        render(input.value);
        listEl.querySelector(".is-selected")?.scrollIntoView({ block: "nearest" });
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (items.length) {
        selectedIndex = (selectedIndex - 1 + items.length) % items.length;
        render(input.value);
        listEl.querySelector(".is-selected")?.scrollIntoView({ block: "nearest" });
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      runSelected();
    }
  });

  listEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-cmd-idx]");
    if (!btn) return;
    selectedIndex = Number(btn.getAttribute("data-cmd-idx")) || 0;
    runSelected();
  });

  const triggerBtn = $("header-kbd-trigger");
  if (triggerBtn) {
    triggerBtn.addEventListener("click", () => ctrl.open(triggerBtn));
  }

  return ctrl;
}
