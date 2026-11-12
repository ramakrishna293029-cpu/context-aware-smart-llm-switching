/**
 * @file components/dialog.js
 * @description Accessible native <dialog> controller with background inert management
 * and focus restoration back to the triggering element.
 */

const activeTriggers = new WeakMap();

function setBackgroundInert(isInert) {
  const appLayout = document.getElementById("app-layout");
  if (!appLayout) return;
  appLayout.inert = Boolean(isInert);
}

/**
 * Attaches standard accessible modal lifecycle to a <dialog> element.
 * @param {HTMLDialogElement} dialog
 * @param {{ onOpen?: () => void, onClose?: () => void }} [hooks]
 */
export function createDialogController(dialog, hooks = {}) {
  if (!dialog) {
    return {
      open() {},
      close() {},
      isOpen: () => false,
    };
  }

  let wired = false;
  const ensureWired = () => {
    if (wired) return;
    wired = true;

    // Close on backdrop click
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog) {
        close();
      }
    });

    // Native Esc cancellation
    dialog.addEventListener("cancel", (e) => {
      e.preventDefault();
      close();
    });

    dialog.addEventListener("close", () => {
      const anyStillOpen = document.querySelector("dialog[open]");
      if (!anyStillOpen) {
        setBackgroundInert(false);
      }
      const trigger = activeTriggers.get(dialog);
      if (trigger && typeof trigger.focus === "function" && trigger.isConnected) {
        trigger.focus();
      }
      activeTriggers.delete(dialog);
      hooks.onClose?.();
    });
  };

  function open(triggerEl = null) {
    ensureWired();
    const opener = triggerEl || document.activeElement;
    if (typeof HTMLElement !== "undefined" && opener instanceof HTMLElement && opener !== document.body && !dialog.contains?.(opener)) {
      activeTriggers.set(dialog, opener);
    }
    setBackgroundInert(true);
    if (!dialog.open) {
      if (typeof dialog.showModal === "function") {
        dialog.showModal();
      } else {
        dialog.setAttribute("open", "true");
      }
    }
    hooks.onOpen?.();
  }

  function close() {
    if (dialog.open) {
      if (typeof dialog.close === "function") {
        dialog.close();
      } else {
        dialog.removeAttribute("open");
        dialog.dispatchEvent(new Event("close"));
      }
    }
  }

  return {
    open,
    close,
    isOpen: () => Boolean(dialog.open),
  };
}
