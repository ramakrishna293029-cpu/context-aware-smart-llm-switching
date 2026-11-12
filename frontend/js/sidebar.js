/**
 * @file sidebar.js
 * @description Sidebar Navigation, Conversation Filtering, Inline Rename/Delete + Undo,
 * and Apple-Design Velocity-Projected Mobile Swipe Drawer.
 */

import { $, $$, escapeHtml, showToast } from "./utils.js";
import { AppStore } from "./store.js";

export const isMobile = () => typeof window !== "undefined" && window.innerWidth <= 900;

let _sessionManager = null;
let _onNewChat = null;
let _onSwitchSession = null;
let _onToggleTheme = null;
let _onOpenSettings = null;
let _onOpenPalette = null;
let _onSwitchView = null;
let _onStopGeneration = null;
let _editingSessionId = null;
let _confirmDeleteId = null;
let _swipeWired = false;
let _shortcutsWired = false;
let _sidebarWired = false;

function rubberband(offset, max, resistance = 0.35) {
  if (offset <= 0) return Math.max(offset * resistance, -48);
  if (offset <= max) return offset;
  return max + (offset - max) * resistance;
}

function project(velocityPxPerMs, decelSeconds = 0.16) {
  return velocityPxPerMs * decelSeconds * 1000;
}

export function openMobileSidebar() {
  const sidebar = $("sidebar");
  const backdrop = $("sidebar-backdrop");
  const mainCanvas = $("main-canvas");
  if (!sidebar) return;
  sidebar.style.transform = "";
  sidebar.classList.add("mobile-open");
  if (backdrop) backdrop.classList.add("open");
  if (mainCanvas) mainCanvas.inert = true;
  $("sidebar-open-btn")?.setAttribute("aria-expanded", "true");
}

export function closeMobileSidebar() {
  const sidebar = $("sidebar");
  const backdrop = $("sidebar-backdrop");
  const mainCanvas = $("main-canvas");
  if (!sidebar) return;
  sidebar.style.transform = "";
  sidebar.classList.remove("mobile-open");
  if (backdrop) backdrop.classList.remove("open");
  if (mainCanvas) mainCanvas.inert = false;
  $("sidebar-open-btn")?.setAttribute("aria-expanded", "false");
}

export function toggleDesktopSidebar() {
  const layout = $("app-layout");
  if (!layout) return;
  if (isMobile()) {
    const isOpen = $("sidebar")?.classList.contains("mobile-open");
    if (isOpen) closeMobileSidebar();
    else openMobileSidebar();
    return;
  }
  layout.classList.toggle("sidebar-collapsed");
}

function setupSwipeDrawer() {
  if (_swipeWired || typeof document === "undefined") return;
  const sidebar = $("sidebar");
  const backdrop = $("sidebar-backdrop");
  if (!sidebar) return;
  _swipeWired = true;

  let tracking = false;
  let mode = null; // "open" | "close"
  let startX = 0;
  let startY = 0;
  let lastX = 0;
  let lastT = 0;
  let velocity = 0;
  let drawerWidth = 300;
  let lockedAxis = false;

  const resetTransform = () => {
    sidebar.classList.remove("is-dragging");
    sidebar.style.transform = "";
  };

  // Edge swipe from left 24px on document
  document.addEventListener("pointerdown", (e) => {
    if (!isMobile()) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    const isOpen = sidebar.classList.contains("mobile-open");
    if (!isOpen && e.clientX <= 24) {
      tracking = true;
      mode = "open";
    } else if (isOpen && (e.target === backdrop || sidebar.contains(e.target))) {
      tracking = true;
      mode = "close";
    } else {
      return;
    }
    drawerWidth = sidebar.getBoundingClientRect().width || 300;
    startX = e.clientX;
    startY = e.clientY;
    lastX = startX;
    lastT = performance.now();
    velocity = 0;
    lockedAxis = false;
  });

  document.addEventListener("pointermove", (e) => {
    if (!tracking || !isMobile()) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    if (!lockedAxis) {
      if (Math.abs(dy) > Math.abs(dx) + 6) {
        tracking = false;
        resetTransform();
        return;
      }
      if (Math.abs(dx) > 8) {
        lockedAxis = true;
        sidebar.classList.add("is-dragging");
        try { sidebar.setPointerCapture?.(e.pointerId); } catch {}
      } else {
        return;
      }
    }

    const now = performance.now();
    const dt = Math.max(8, now - lastT);
    velocity = (e.clientX - lastX) / dt;
    lastX = e.clientX;
    lastT = now;

    if (mode === "open") {
      const pos = Math.min(0, -drawerWidth + rubberband(dx, drawerWidth));
      sidebar.style.transform = `translateX(${pos}px)`;
    } else {
      const clamped = Math.min(0, Math.max(-drawerWidth * 1.15, dx));
      sidebar.style.transform = `translateX(${clamped}px)`;
    }
  });

  const endSwipe = (e) => {
    if (!tracking) return;
    tracking = false;
    resetTransform();
    if (!lockedAxis) return;
    const dx = (e.clientX ?? lastX) - startX;
    const projected = dx + project(velocity);
    if (mode === "open") {
      if (projected > drawerWidth * 0.42) openMobileSidebar();
      else closeMobileSidebar();
    } else {
      if (projected < -drawerWidth * 0.35) closeMobileSidebar();
      else openMobileSidebar();
    }
  };

  document.addEventListener("pointerup", endSwipe);
  document.addEventListener("pointercancel", endSwipe);
}

function getDateBucket(ts) {
  if (!ts) return "Older";
  const now = new Date();
  const d = new Date(ts);
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const diffDays = (startToday - new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()) / 86400000;
  if (diffDays <= 0) return "Today";
  if (diffDays <= 1) return "Yesterday";
  if (diffDays <= 7) return "Previous 7 days";
  return "Older";
}

export function renderSessionList(filterText = null) {
  const listEl = $("session-list");
  const countEl = $("sessions-count-badge");
  const searchInput = $("session-search-input");
  if (!listEl || !_sessionManager) return;

  const query = (filterText !== null ? filterText : searchInput?.value || "").trim().toLowerCase();
  const all = _sessionManager.getAll();
  const active = _sessionManager.getActive();
  if (countEl) countEl.textContent = String(all.length);

  const filtered = query
    ? all.filter((s) => (s.title || "").toLowerCase().includes(query))
    : all;

  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-cell">${query ? "No matching conversations" : "No conversations yet"}</div>`;
    return;
  }

  let html = "";
  let lastBucket = null;

  for (const s of filtered) {
    const bucket = getDateBucket(s.updatedAt || s.createdAt);
    if (bucket !== lastBucket) {
      lastBucket = bucket;
      html += `<div class="session-group-label">${escapeHtml(bucket)}</div>`;
    }

    const isActive = active && s.id === active.id;
    if (_confirmDeleteId === s.id) {
      html += `
        <div class="session-confirm-row" role="listitem">
          <span>Delete "${escapeHtml((s.title || "Chat").slice(0, 18))}"?</span>
          <div class="inline-confirm-actions">
            <button type="button" class="btn-danger-ghost btn-sm" data-confirm-del="${escapeHtml(s.id)}">Delete</button>
            <button type="button" class="btn-ghost btn-sm" data-cancel-del="1">Cancel</button>
          </div>
        </div>`;
      continue;
    }

    if (_editingSessionId === s.id) {
      html += `
        <div class="session-item${isActive ? " active" : ""}" role="listitem" data-session-id="${escapeHtml(s.id)}">
          <input type="text" class="session-rename-input" value="${escapeHtml(s.title)}" data-rename-input="${escapeHtml(s.id)}" aria-label="Rename conversation" />
        </div>`;
      continue;
    }

    const msgCount = Array.isArray(s.messages) ? s.messages.length : 0;
    html += `
      <div class="session-item${isActive ? " active" : ""}" role="listitem" tabindex="0" data-session-id="${escapeHtml(s.id)}">
        <div class="session-item-main">
          <div class="session-item-title">${escapeHtml(s.title || "New Conversation")}</div>
          <div class="session-item-meta"><span>${msgCount} ${msgCount === 1 ? "msg" : "msgs"}</span></div>
        </div>
        <div class="session-item-actions">
          <button type="button" class="session-action-btn" data-action="rename" data-id="${escapeHtml(s.id)}" title="Rename conversation" aria-label="Rename conversation">Edit</button>
          <button type="button" class="session-action-btn danger" data-action="delete" data-id="${escapeHtml(s.id)}" title="Delete conversation" aria-label="Delete conversation">&times;</button>
        </div>
      </div>`;
  }

  listEl.innerHTML = html;

  if (_editingSessionId) {
    const inp = listEl.querySelector(`[data-rename-input="${_editingSessionId}"]`);
    if (inp) {
      inp.focus();
      inp.select();
    }
  }
}

export function updateActiveSessionHeader(session) {
  const titleEl = $("active-session-title");
  if (titleEl) {
    titleEl.textContent = session?.title || "New Conversation";
  }
}

function wireKeyboardShortcuts() {
  if (_shortcutsWired || typeof document === "undefined") return;
  _shortcutsWired = true;
  document.addEventListener("keydown", (e) => {
    const mod = e.metaKey || e.ctrlKey;
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    const isTyping = tag === "input" || tag === "textarea" || tag === "select";

    if (mod && e.key.toLowerCase() === "k") {
      e.preventDefault();
      _onOpenPalette?.();
      return;
    }
    if (mod && e.key.toLowerCase() === "b") {
      e.preventDefault();
      toggleDesktopSidebar();
      return;
    }
    if (mod && e.key.toLowerCase() === "n") {
      e.preventDefault();
      _onNewChat?.();
      return;
    }
    if (mod && e.key === ",") {
      e.preventDefault();
      _onOpenSettings?.();
      return;
    }
    if (e.key === "/" && !isTyping && !mod) {
      e.preventDefault();
      $("query-input")?.focus();
      return;
    }
    if (e.key === "Escape") {
      if (AppStore.isStreaming && typeof _onStopGeneration === "function") {
        e.preventDefault();
        _onStopGeneration();
      }
      closeMobileSidebar();
      $("limits-popover")?.classList.add("hidden");
      $("limits-popover-btn")?.setAttribute("aria-expanded", "false");
      $("clear-chats-menu")?.classList.add("hidden");
    }
  });
}

export function setupSidebarControls({
  sessionManager,
  onNewChat,
  onSwitchSession,
  onToggleTheme,
  onOpenSettings,
  onOpenPalette,
  onSwitchView,
  onStopGeneration,
}) {
  _sessionManager = sessionManager;
  _onNewChat = onNewChat;
  _onSwitchSession = onSwitchSession;
  _onToggleTheme = onToggleTheme;
  _onOpenSettings = onOpenSettings;
  _onOpenPalette = onOpenPalette;
  _onSwitchView = onSwitchView;
  _onStopGeneration = onStopGeneration;

  if (_sidebarWired || typeof document === "undefined") {
    renderSessionList();
    return;
  }
  _sidebarWired = true;

  setupSwipeDrawer();
  wireKeyboardShortcuts();

  if (typeof window !== "undefined") {
    window.addEventListener("resize", () => {
      if (!isMobile() && $("sidebar")?.classList.contains("mobile-open")) {
        closeMobileSidebar();
      }
    });
  }

  $("sidebar-collapse-btn")?.addEventListener("click", toggleDesktopSidebar);
  $("sidebar-open-btn")?.addEventListener("click", openMobileSidebar);
  $("sidebar-backdrop")?.addEventListener("click", closeMobileSidebar);

  $("new-chat-btn")?.addEventListener("click", () => {
    _onNewChat?.();
    if (isMobile()) closeMobileSidebar();
  });

  $("theme-toggle-btn")?.addEventListener("click", () => _onToggleTheme?.());
  $("open-settings-btn")?.addEventListener("click", (e) => _onOpenSettings?.(e.currentTarget));

  $$(".sidebar-nav-item[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const view = btn.getAttribute("data-view");
      if (view) _onSwitchView?.(view);
      if (isMobile()) closeMobileSidebar();
    });
  });

  const searchInput = $("session-search-input");
  const clearSearchBtn = $("clear-search-btn");
  if (searchInput) {
    searchInput.addEventListener("input", () => {
      const val = searchInput.value;
      clearSearchBtn?.classList.toggle("hidden", !val);
      renderSessionList(val);
    });
  }
  clearSearchBtn?.addEventListener("click", () => {
    if (searchInput) {
      searchInput.value = "";
      clearSearchBtn.classList.add("hidden");
      renderSessionList("");
    }
  });

  // Inline Clear Chats Menu (replaces native confirm())
  const clearBtn = $("clear-all-sessions-btn");
  const clearMenu = $("clear-chats-menu");
  clearBtn?.addEventListener("click", () => clearMenu?.classList.toggle("hidden"));
  $("cancel-clear-all-btn")?.addEventListener("click", () => clearMenu?.classList.add("hidden"));

  $("clear-old-sessions-btn")?.addEventListener("click", () => {
    clearMenu?.classList.add("hidden");
    const prevAll = JSON.parse(JSON.stringify(_sessionManager.getAll()));
    const prevActive = _sessionManager.activeSessionId;
    const removed = _sessionManager.deleteOtherSessions();
    renderSessionList();
    if (removed.length) {
      showToast(`Removed ${removed.length} older chat${removed.length === 1 ? "" : "s"}`, "info", {
        actionLabel: "Undo",
        onAction: () => {
          _sessionManager.restoreAllSessions(prevAll, prevActive);
          renderSessionList();
        },
      });
    } else {
      showToast("No other conversations to clear", "info");
    }
  });

  $("confirm-clear-all-btn")?.addEventListener("click", () => {
    clearMenu?.classList.add("hidden");
    const prevAll = JSON.parse(JSON.stringify(_sessionManager.getAll()));
    const prevActive = _sessionManager.activeSessionId;
    const fresh = _sessionManager.clearAll();
    renderSessionList();
    _onSwitchSession?.(fresh.id, fresh);
    showToast("Cleared all conversations", "info", {
      actionLabel: "Undo",
      onAction: () => {
        _sessionManager.restoreAllSessions(prevAll, prevActive);
        const restored = _sessionManager.getActive();
        renderSessionList();
        if (restored) _onSwitchSession?.(restored.id, restored);
      },
    });
  });

  const listEl = $("session-list");
  if (listEl) {
    listEl.addEventListener("click", (e) => {
      const confirmDel = e.target.closest("[data-confirm-del]");
      if (confirmDel) {
        const id = confirmDel.getAttribute("data-confirm-del");
        const { removed, idx } = _sessionManager.deleteSession(id);
        _confirmDeleteId = null;
        const active = _sessionManager.getActive();
        AppStore.activeSessionId = active?.id || null;
        renderSessionList();
        if (active) _onSwitchSession?.(active.id, active);
        if (removed) {
          showToast(`Deleted "${removed.title}"`, "info", {
            actionLabel: "Undo",
            onAction: () => {
              const restored = _sessionManager.restoreSessionSnapshot(removed, idx);
              if (restored) _onSwitchSession?.(restored.id, restored);
              renderSessionList();
            },
          });
        }
        return;
      }

      if (e.target.closest("[data-cancel-del]")) {
        _confirmDeleteId = null;
        renderSessionList();
        return;
      }

      const actionBtn = e.target.closest(".session-action-btn[data-action]");
      if (actionBtn) {
        e.stopPropagation();
        const act = actionBtn.getAttribute("data-action");
        const id = actionBtn.getAttribute("data-id");
        if (act === "rename") {
          _editingSessionId = id;
          _confirmDeleteId = null;
          renderSessionList();
        } else if (act === "delete") {
          _confirmDeleteId = id;
          _editingSessionId = null;
          renderSessionList();
        }
        return;
      }

      const item = e.target.closest(".session-item[data-session-id]");
      if (!item || _editingSessionId) return;
      const id = item.getAttribute("data-session-id");
      if (id && _sessionManager.switchSession(id)) {
        const active = _sessionManager.getActive();
        AppStore.activeSessionId = active?.id || null;
        _onSwitchSession?.(id, active);
        renderSessionList();
        if (isMobile()) closeMobileSidebar();
      }
    });

    const commitRename = (inp) => {
      const id = inp.getAttribute("data-rename-input");
      const val = inp.value.trim();
      _editingSessionId = null;
      if (id && val) {
        _sessionManager.renameSession(id, val);
        updateActiveSessionHeader(_sessionManager.getActive());
      }
      renderSessionList();
    };

    listEl.addEventListener("keydown", (e) => {
      const inp = e.target.closest("[data-rename-input]");
      if (inp) {
        if (e.key === "Enter") {
          e.preventDefault();
          commitRename(inp);
        } else if (e.key === "Escape") {
          _editingSessionId = null;
          renderSessionList();
        }
        return;
      }

      const item = e.target.closest(".session-item[data-session-id]");
      if (item && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        item.click();
      }
    });

    listEl.addEventListener("focusout", (e) => {
      const inp = e.target.closest("[data-rename-input]");
      if (inp) commitRename(inp);
    });
  }

  renderSessionList();
}
