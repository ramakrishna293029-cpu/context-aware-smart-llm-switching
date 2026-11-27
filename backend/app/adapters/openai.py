"""OpenAI-compatible adapter (OpenRouter, Groq, OpenAI, Ollama, vLLM, Azure).

Speaks standard /chat/completions protocol over HTTP.
Supports unary generate() and streaming stream_chunks() / stream()
with reasoning token extraction and comprehensive error taxonomy.
"""

import email.utils
import json
import re
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional

import httpx

from ..config import settings
from ..schemas import ChatMessage
from .base import (
    ContextLengthExceededError,
    InvalidApiKeyError,
    InvalidResponseError,
    LLMAdapter,
    LLMAdapterError,
    LLMResult,
    ModelUnavailableError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    StreamChunk,
)

if TYPE_CHECKING:
    from ..registry import ModelSpec

_STATUS_ERRORS = {
    400: InvalidResponseError,
    401: InvalidApiKeyError,
    402: ProviderUnavailableError,
    403: InvalidApiKeyError,
    404: ModelUnavailableError,
    408: ProviderTimeoutError,
    413: ContextLengthExceededError,
    429: RateLimitError,
    500: ProviderUnavailableError,
    502: ProviderUnavailableError,
    503: ProviderUnavailableError,
    504: ProviderTimeoutError,
}

_CONTEXT_ERR_PATTERNS = (
    "context_length_exceeded",
    "maximum context length",
    "too many tokens",
    "token limit",
    "request too large",
    "reduce the length",
    "exceeds the maximum",
    "max_tokens",
    "tpm",
)

THINK_REGEX = re.compile(r"<think>(.*?)</think>", re.DOTALL)


RETRY_IN_REGEX = re.compile(r"try again in ([\d\.]+)\s*(s|sec|seconds|ms)?", re.IGNORECASE)


def _parse_retry_after(resp: httpx.Response, body_text: Optional[str] = None) -> Optional[float]:
    """Parse numeric seconds or HTTP-date from Retry-After header or response body message."""
    resp_headers = getattr(resp, "headers", None)
    if resp_headers and hasattr(resp_headers, "get"):
        raw = resp_headers.get("retry-after") or resp_headers.get("Retry-After")
        if raw:
            raw = raw.strip()
            try:
                val = float(raw)
                return max(0.0, val)
            except (ValueError, TypeError):
                pass

            try:
                target_dt = email.utils.parsedate_to_datetime(raw)
                if target_dt is not None:
                    if target_dt.tzinfo is None:
                        target_dt = target_dt.replace(tzinfo=timezone.utc)
                    now = datetime.now(timezone.utc)
                    diff = (target_dt - now).total_seconds()
                    return max(0.0, diff)
            except Exception:
                pass

    if body_text:
        m = RETRY_IN_REGEX.search(body_text)
        if m:
            val_str, unit = m.group(1), (m.group(2) or "s").lower()
            try:
                val = float(val_str)
                if unit == "ms":
                    val /= 1000.0
                return max(0.0, val)
            except (ValueError, TypeError):
                pass

    return None


def _error_from_sse_chunk(model: "ModelSpec", error_val: Any) -> LLMAdapterError:
    """Map mid-stream SSE error payload to typed LLMAdapterError."""
    code: Optional[int] = None
    msg: str = ""
    if isinstance(error_val, dict):
        raw_code = error_val.get("code") or error_val.get("status") or error_val.get("status_code")
        msg = str(error_val.get("message") or error_val)
        if raw_code is not None:
            try:
                code = int(raw_code)
            except (ValueError, TypeError):
                code = None
    else:
        msg = str(error_val)

    if code == 400:
        cls = InvalidResponseError
    elif code in (401, 403):
        cls = InvalidApiKeyError
    elif code == 402:
        cls = ProviderUnavailableError
    elif code == 404:
        cls = ModelUnavailableError
    elif code in (408, 504):
        cls = ProviderTimeoutError
    elif code == 429:
        cls = RateLimitError
    elif code in (500, 502, 503):
        cls = ProviderUnavailableError
    else:
        cls = ProviderUnavailableError

    return cls(
        f"Provider '{model.provider}' ({model.endpoint_model}) stream error: {msg}",
        status_code=code,
    )


def _build_url(model: "ModelSpec") -> str:
    base = (model.base_url or "").rstrip("/")
    if not base:
        base = "https://api.openai.com/v1"
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _build_headers(model: "ModelSpec") -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
    }
    if model.api_key:
        headers["Authorization"] = f"Bearer {model.api_key}"

    if "openrouter" in (model.base_url or "").lower() or model.provider == "openrouter":
        headers["HTTP-Referer"] = "http://localhost:8000"
        headers["X-Title"] = "Context-Aware Smart LLM Switching"

    return headers


def _payload(
    model: "ModelSpec",
    messages: List[ChatMessage],
    stream: bool = False,
    json_mode: bool = False,
    max_tokens: Optional[int] = None,
) -> dict:
    from ..eligibility import bandwidth_tracker

    req_max_tokens = max_tokens or settings.default_max_output_tokens
    if model.provider == "groq":
        # Estimate input tokens from prompt and history (~4 chars per token)
        est_input = sum((len(m.content or "") // 4) + 4 for m in messages)
        # Adapt to live org TPM cap if calibrated; otherwise conservative free-tier 8,000 TPM safety floor
        observed_org_tpm = bandwidth_tracker.get_org_tpm(model.model_id)
        if observed_org_tpm and observed_org_tpm > 8500:
            headroom = max(512, observed_org_tpm - est_input - 256)
            req_max_tokens = min(req_max_tokens, headroom)
        elif est_input > 3500:
            safe_max = max(256, min(req_max_tokens, 7500 - est_input, 1000))
            req_max_tokens = safe_max
        else:
            req_max_tokens = min(req_max_tokens, 2048)

    is_o_series = any(model.endpoint_model.startswith(p) for p in ("o1", "o3", "o4"))
    body: Dict[str, Any] = {
        "model": model.endpoint_model,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
        "stream": stream,
    }
    if is_o_series:
        body["max_completion_tokens"] = req_max_tokens
    else:
        body["max_tokens"] = req_max_tokens
        body["temperature"] = 0.2 if json_mode else 0.7
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if stream:
        is_openrouter = model.provider == "openrouter" or "openrouter" in (model.base_url or "").lower()
        if not is_openrouter:
            body["stream_options"] = {"include_usage": True}
        else:
            body.pop("stream_options", None)
    return body


def _error_from_response(model: "ModelSpec", resp: httpx.Response) -> LLMAdapterError:
    body = ""
    try:
        data = resp.json()
        if isinstance(data, dict):
            err_obj = data.get("error")
            if isinstance(err_obj, dict):
                body = err_obj.get("message", "") or resp.text[:250]
            elif isinstance(err_obj, str):
                body = err_obj
            else:
                body = resp.text[:250]
        else:
            body = resp.text[:250]
    except Exception:
        body = resp.text[:250] if hasattr(resp, "text") else ""

    body = (body or "").strip() or f"status {resp.status_code}"
    body_lower = body.lower()
    if resp.status_code == 413 or (
        resp.status_code in (400, 422)
        and any(p in body_lower for p in _CONTEXT_ERR_PATTERNS)
    ) or (
        resp.status_code == 429
        and ("tokens per minute" in body_lower or "tpm" in body_lower or "request too large" in body_lower)
    ):
        error_cls = ContextLengthExceededError
    else:
        error_cls = _STATUS_ERRORS.get(resp.status_code, ProviderUnavailableError)
    retry_s = _parse_retry_after(resp, body)
    return error_cls(
        f"Provider '{model.provider}' ({model.endpoint_model}): HTTP {resp.status_code} - {body}",
        status_code=resp.status_code,
        retry_after_s=retry_s,
    )


def _record_rate_limit_headers(model: "ModelSpec", resp_headers: Any) -> None:
    if not resp_headers or not hasattr(resp_headers, "get"):
        return
    from ..eligibility import bandwidth_tracker

    # Normalize case-insensitive lookup across dict or httpx.Headers
    limit_tok_raw = resp_headers.get("x-ratelimit-limit-tokens")
    if limit_tok_raw is not None:
        try:
            limit_tok = int(float(limit_tok_raw))
            if limit_tok > 0:
                bandwidth_tracker.record_org_tpm(model.model_id, limit_tok, ttl_s=300.0)
        except (ValueError, TypeError):
            pass

    rem_tok_raw = resp_headers.get("x-ratelimit-remaining-tokens")
    if rem_tok_raw is None:
        return
    try:
        rem_tok = int(float(rem_tok_raw))
        if rem_tok > 0 and rem_tok < model.effective_context_window:
            bandwidth_tracker.record_cap(model.model_id, max(1024, rem_tok), ttl_s=30.0)
    except (ValueError, TypeError):
        pass


def _extract_reasoning_and_content(raw_text: str) -> tuple[str, Optional[str]]:
    """Extract reasoning text if embedded in <think>...</think> tags."""
    if not raw_text:
        return "", None

    match = THINK_REGEX.search(raw_text)
    if match:
        reasoning = match.group(1).strip()
        cleaned_content = THINK_REGEX.sub("", raw_text).strip()
        return cleaned_content, reasoning
    return raw_text, None


class OpenAICompatibleAdapter(LLMAdapter):
    """Unified adapter for all OpenAI-compatible /chat/completions APIs with persistent connection pooling."""
    provider = "openai"

    def __init__(self, provider_name: str = "openai", client: Optional[httpx.AsyncClient] = None):
        self.provider = provider_name
        self._last_result: Optional[LLMResult] = None
        self._client: Optional[httpx.AsyncClient] = client
        self._owns_client: bool = client is None

    def _get_client(self) -> httpx.AsyncClient:
        """Return the reusable httpx.AsyncClient with keep-alive and connection pooling."""
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
                keepalive_expiry=30.0,
            )
            timeout = httpx.Timeout(
                timeout=settings.request_timeout_seconds,
                connect=5.0,
                read=settings.request_timeout_seconds,
                write=10.0,
                pool=10.0,
            )
            self._client = httpx.AsyncClient(limits=limits, timeout=timeout)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Gracefully close the pooled HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def last_result(self) -> Optional[LLMResult]:
        """Usage from the most recent call."""
        return self._last_result

    def supports_streaming(self) -> bool:
        return True

    async def generate(
        self,
        model: "ModelSpec",
        messages: List[ChatMessage],
        json_mode: bool = False,
        **kwargs: Any,
    ) -> LLMResult:
        url = _build_url(model)
        headers = _build_headers(model)
        max_tokens = kwargs.get("max_tokens")
        payload = _payload(model, messages, stream=False, json_mode=json_mode, max_tokens=max_tokens)

        client = self._get_client()
        t0 = time.perf_counter()

        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"Provider '{model.provider}' timed out: {exc}") from exc
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(f"Provider '{model.provider}' unreachable: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Provider request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            raise _error_from_response(model, resp)

        try:
            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                raise InvalidResponseError(f"No choices in response from {model.provider}")

            msg = choices[0].get("message", {})
            raw_text = msg.get("content", "") or ""
            reasoning_field = msg.get("reasoning_content") or msg.get("reasoning")

            content, reasoning_from_tag = _extract_reasoning_and_content(raw_text)
            reasoning_content = reasoning_field or reasoning_from_tag

            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens") or 0
            output_tokens = usage.get("completion_tokens") or 0
            reasoning_tokens = usage.get("completion_tokens_details", {}).get("reasoning_tokens")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise InvalidResponseError(
                f"Provider '{model.provider}' returned unparseable response: {resp.text[:200]}"
            ) from exc

        resp_headers = getattr(resp, "headers", None)
        _record_rate_limit_headers(model, resp_headers)
        header_gen_id = resp_headers.get("x-generation-id") if resp_headers is not None and hasattr(resp_headers, "get") else None
        generation_id = data.get("id") or header_gen_id
        raw_cost = usage.get("cost")
        cost_usd: Optional[float] = None
        if raw_cost is not None:
            try:
                cost_usd = float(raw_cost)
            except (ValueError, TypeError):
                cost_usd = None

        has_usage = bool(input_tokens or output_tokens or cost_usd is not None)
        usage_source = "provider" if has_usage else "unavailable"
        result = LLMResult(
            content=content,
            text=content,
            reasoning_content=reasoning_content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_in=input_tokens,
            tokens_out=output_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            generation_id=generation_id,
            model_id=model.model_id,
            raw_response=data,
            usage_source=usage_source,
            ttft_ms=latency_ms,
        )
        self._last_result = result
        return result

    async def stream_chunks(
        self,
        model: "ModelSpec",
        messages: List[ChatMessage],
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream structured StreamChunk deltas capturing reasoning vs content."""
        url = _build_url(model)
        headers = _build_headers(model)
        max_tokens = kwargs.get("max_tokens")
        payload = _payload(model, messages, stream=True, max_tokens=max_tokens)

        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        full_content_parts: List[str] = []
        full_reasoning_parts: List[str] = []
        usage: Dict[str, Any] = {}
        generation_id: Optional[str] = None

        in_think_block = False

        client = self._get_client()
        try:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code != 200:
                        await resp.aread()
                        raise _error_from_response(model, resp)

                    resp_headers = getattr(resp, "headers", None)
                    _record_rate_limit_headers(model, resp_headers)
                    generation_id = resp_headers.get("x-generation-id") if resp_headers is not None and hasattr(resp_headers, "get") else None

                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue

                        data_str = line[len("data:"):].strip()
                        if data_str == "[DONE]":
                            break

                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if isinstance(chunk, dict):
                            if chunk.get("error"):
                                raise _error_from_sse_chunk(model, chunk["error"])
                            if chunk.get("id"):
                                generation_id = chunk["id"]
                            if "usage" in chunk and chunk["usage"]:
                                usage = chunk["usage"]

                        choices = chunk.get("choices", []) if isinstance(chunk, dict) else []
                        if choices:
                            delta = choices[0].get("delta", {})

                            # 1. Native reasoning_content field (Groq / DeepSeek / OpenAI)
                            reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
                            if reasoning_delta:
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                                full_reasoning_parts.append(reasoning_delta)
                                yield StreamChunk(reasoning_text=reasoning_delta, raw_chunk=chunk)

                            # 2. Regular content delta
                            content_delta = delta.get("content")
                            if content_delta:
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0

                                # Handle inline <think> tags if model embeds them in content
                                if "<think>" in content_delta:
                                    in_think_block = True
                                    parts = content_delta.split("<think>", 1)
                                    if parts[0]:
                                        full_content_parts.append(parts[0])
                                        yield StreamChunk(text=parts[0], raw_chunk=chunk)
                                    content_delta = parts[1]

                                if in_think_block:
                                    if "</think>" in content_delta:
                                        think_parts = content_delta.split("</think>", 1)
                                        full_reasoning_parts.append(think_parts[0])
                                        yield StreamChunk(reasoning_text=think_parts[0], raw_chunk=chunk)
                                        in_think_block = False
                                        if think_parts[1]:
                                            full_content_parts.append(think_parts[1])
                                            yield StreamChunk(text=think_parts[1], raw_chunk=chunk)
                                    else:
                                        full_reasoning_parts.append(content_delta)
                                        yield StreamChunk(reasoning_text=content_delta, raw_chunk=chunk)
                                else:
                                    full_content_parts.append(content_delta)
                                    yield StreamChunk(text=content_delta, raw_chunk=chunk)

        except httpx.HTTPError:
            if not full_content_parts and not full_reasoning_parts:
                raise
            # Fallback to non-streaming generate if stream connection fails midway
            res = await self.generate(model, messages, **kwargs)
            self._last_result = res
            already_sent = "".join(full_content_parts)
            already_reasoning = "".join(full_reasoning_parts)
            if res.reasoning_content and not full_reasoning_parts:
                yield StreamChunk(reasoning_text=res.reasoning_content)
            elif res.reasoning_content and already_reasoning and res.reasoning_content.startswith(already_reasoning):
                remaining_reasoning = res.reasoning_content[len(already_reasoning):]
                if remaining_reasoning:
                    yield StreamChunk(reasoning_text=remaining_reasoning)
            if res.content:
                if res.content.startswith(already_sent):
                    remaining = res.content[len(already_sent):]
                    if remaining:
                        yield StreamChunk(text=remaining)
                elif already_sent in res.content:
                    idx = res.content.find(already_sent) + len(already_sent)
                    remaining = res.content[idx:]
                    if remaining:
                        yield StreamChunk(text=remaining)
                else:
                    yield StreamChunk(text=res.content)
            yield StreamChunk(
                is_final=True,
                tokens_in=res.input_tokens,
                tokens_out=res.output_tokens,
                latency_ms=res.latency_ms,
                cost_usd=res.cost_usd,
                generation_id=res.generation_id,
            )
            return

        total_latency_ms = (time.perf_counter() - t0) * 1000.0
        final_text = "".join(full_content_parts)
        final_reasoning = "".join(full_reasoning_parts) if full_reasoning_parts else None

        raw_cost = usage.get("cost") if isinstance(usage, dict) else None
        cost_usd: Optional[float] = None
        if raw_cost is not None:
            try:
                cost_usd = float(raw_cost)
            except (ValueError, TypeError):
                cost_usd = None

        has_usage = bool(
            (usage.get("prompt_tokens") if isinstance(usage, dict) else None)
            or (usage.get("completion_tokens") if isinstance(usage, dict) else None)
            or cost_usd is not None
        )
        input_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        output_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        reasoning_tokens = (
            usage.get("completion_tokens_details", {}).get("reasoning_tokens")
            if isinstance(usage, dict)
            else None
        )
        usage_source = "provider" if has_usage else "unavailable"

        result = LLMResult(
            content=final_text,
            text=final_text,
            reasoning_content=final_reasoning,
            input_tokens=input_tokens or 0,
            output_tokens=output_tokens or 0,
            tokens_in=input_tokens or 0,
            tokens_out=output_tokens or 0,
            reasoning_tokens=reasoning_tokens,
            latency_ms=total_latency_ms,
            cost_usd=cost_usd,
            generation_id=generation_id,
            model_id=model.model_id,
            usage_source=usage_source,
            ttft_ms=ttft_ms or total_latency_ms,
        )
        self._last_result = result

        yield StreamChunk(
            text="",
            is_final=True,
            tokens_in=input_tokens,
            tokens_out=output_tokens,
            latency_ms=total_latency_ms,
            usage_source=usage_source,
            reasoning_tokens=reasoning_tokens,
            ttft_ms=ttft_ms or total_latency_ms,
            cost_usd=cost_usd,
            generation_id=generation_id,
        )

    async def stream(
        self,
        model: "ModelSpec",
        messages: List[ChatMessage],
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream plain text deltas for backwards compatibility."""
        async for chunk in self.stream_chunks(model, messages, **kwargs):
            if chunk.text:
                yield chunk.text