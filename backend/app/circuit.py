"""Per-model and provider circuit breaker with :free isolation and Retry-After support."""

from collections import defaultdict
import threading
import time
from typing import Any, Dict, Optional, Tuple, Union


class ProviderCircuit:
    def __init__(self, fail_threshold: int = 2, cooldown_s: float = 30.0):
        self.fail_threshold = fail_threshold
        self.cooldown_s = cooldown_s
        self._fails: Dict[str, int] = defaultdict(int)
        self._open_until: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _resolve_keys(self, target: Any) -> Tuple[str, Optional[str], Optional[str], bool]:
        """Resolves (model_id, provider, endpoint_key, is_free) from target."""
        if hasattr(target, "provider") and hasattr(target, "endpoint_model"):
            provider = getattr(target, "provider", "")
            endpoint_model = getattr(target, "endpoint_model", "")
            model_id = getattr(target, "model_id", f"{provider}:{endpoint_model}")
            in_price = getattr(target, "input_price_per_mtok", None)
            out_price = getattr(target, "output_price_per_mtok", None)
            is_free = bool(
                getattr(target, "is_free", False)
                or ":free" in endpoint_model
                or ":free" in model_id
                or (in_price == 0.0 and out_price == 0.0)
            )
            return model_id, provider, f"{provider}:{endpoint_model}", is_free

        # String target
        s_target = str(target)
        if s_target.startswith("account:"):
            return s_target, s_target.split(":", 1)[1], None, False

        if ":" in s_target:
            parts = s_target.split(":", 1)
            provider = parts[0]
            is_free = ":free" in s_target
            return s_target, provider, s_target, is_free

        if "-" in s_target and any(s_target.startswith(p + "-") for p in ("groq", "gemini", "openai", "openrouter", "ollama")):
            parts = s_target.split("-", 1)
            provider = parts[0]
            is_free = ":free" in s_target
            return s_target, provider, s_target, is_free

        # Fallback raw model_id string
        is_free = ":free" in s_target
        return s_target, None, None, is_free

    def allow(self, target: Any) -> bool:
        """Checks if calls to target model/endpoint/account are currently allowed."""
        model_id, provider, endpoint_key, is_free = self._resolve_keys(target)
        now = time.monotonic()

        with self._lock:
            # 1. Check account-level circuit (auth/billing failure trips entire provider)
            if provider:
                acct_until = self._open_until.get(f"account:{provider}")
                if acct_until is not None:
                    if now < acct_until:
                        return False
                    self._open_until.pop(f"account:{provider}", None)
                    self._fails[f"account:{provider}"] = 0

            # 2. If free model, check free-bucket circuit
            if is_free and provider:
                free_until = self._open_until.get(f"{provider}:free")
                if free_until is not None:
                    if now < free_until:
                        return False
                    self._open_until.pop(f"{provider}:free", None)
                    self._fails[f"{provider}:free"] = 0

            # 3. Check compound endpoint circuit
            if endpoint_key:
                ep_until = self._open_until.get(endpoint_key)
                if ep_until is not None:
                    if now < ep_until:
                        return False
                    self._open_until.pop(endpoint_key, None)
                    self._fails[endpoint_key] = 0

            # 4. Check model_id circuit
            m_until = self._open_until.get(model_id)
            if m_until is not None:
                if now < m_until:
                    return False
                self._open_until.pop(model_id, None)
                self._fails[model_id] = 0

            return True

    def success(self, target: Any) -> None:
        """Records a successful call, clearing open circuit and failure count."""
        model_id, provider, endpoint_key, _ = self._resolve_keys(target)
        with self._lock:
            self._fails[model_id] = 0
            self._open_until.pop(model_id, None)
            if endpoint_key:
                self._fails[endpoint_key] = 0
                self._open_until.pop(endpoint_key, None)

    def failure(
        self,
        target: Any,
        status_code: Optional[int] = None,
        cooldown_s: Optional[float] = None,
    ) -> None:
        """Records a failed call, applying cooldown and isolation according to status and tier."""
        model_id, provider, endpoint_key, is_free = self._resolve_keys(target)
        now = time.monotonic()
        effective_cd = (
            min(300.0, max(float(cooldown_s), self.cooldown_s))
            if cooldown_s is not None
            else self.cooldown_s
        )

        with self._lock:
            # 1. Provider Account-Level Failure: Auth or Billing (401, 402, 403)
            if status_code in (401, 402, 403) and provider:
                acct_key = f"account:{provider}"
                self._open_until[acct_key] = now + effective_cd
                self._fails[acct_key] += 1
                return

            # 2. Rate limit (429): Trip circuit immediately on first occurrence
            if status_code == 429:
                target_key = endpoint_key or model_id
                self._fails[target_key] += 1
                self._open_until[target_key] = now + effective_cd
                if endpoint_key and model_id != endpoint_key:
                    self._fails[model_id] += 1
                    self._open_until[model_id] = now + effective_cd
                return

            # 3. Standard endpoint or model_id failure
            target_key = endpoint_key or model_id
            self._fails[target_key] += 1
            if cooldown_s is not None or self._fails[target_key] >= self.fail_threshold:
                self._open_until[target_key] = now + effective_cd

            if endpoint_key and model_id != endpoint_key:
                self._fails[model_id] += 1
                if cooldown_s is not None or self._fails[model_id] >= self.fail_threshold:
                    self._open_until[model_id] = now + effective_cd

    def reset(self) -> None:
        with self._lock:
            self._fails.clear()
            self._open_until.clear()


circuits = ProviderCircuit()
