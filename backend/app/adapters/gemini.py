"""Gemini adapter for Google Generative Language API (REST v1beta).

Uses official REST API: https://generativelanguage.googleapis.com/v1beta
Supports unary generateContent and streaming streamGenerateContent with metadata.
Includes resilient fallback for Tier 6 (gemini-3.8-flash -> gemini-3.5-flash).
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
    403: InvalidApiKeyError,
    404: ModelUnavailableError,
    408: ProviderTimeoutError,
    413: ContextLengthExceededError,
    429: RateLimitError,
    500: ProviderUnavailableError,
    503: ProviderUnavailableError,
}

_GEMINI_CONTEXT_PATTERNS = (
    "exceeds the maximum number of tokens",
    "input token count",
    "context length",
    "token limit",
    "request payload size exceeds",
)


def _build_headers(model: "ModelSpec") -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
    }
    if model.api_key:
        headers["x-goog-api-key"] = model.api_key
    return headers


def _to_gemini_payload(
    messages: List[ChatMessage],
    max_tokens: Optional[int] = None,
    temperature: float = 0.7,
    json_mode: bool = False,
) -> tuple[dict, str]:
    """Convert ChatMessage list to Gemini contents payload and systemInstruction."""
    gemini_contents: List[Dict[str, Any]] = []
    system_instruction = ""
    for m in messages:
        if m.role == "system":
            if system_instruction:
                system_instruction += "\n\n" + m.content
            else:
                system_instruction = m.content
        else:
            role = "user" if m.role == "user" else "model"
            clean_text = (m.content or "").strip()
            if not clean_text:
                continue
            if gemini_contents and gemini_contents[-1]["role"] == role:
                gemini_contents[-1]["parts"].append({"text": clean_text})
            else:
                gemini_contents.append({"role": role, "parts": [{"text": clean_text}]})

    if not gemini_contents:
        gemini_contents = [{"role": "user", "parts": [{"text": "Hello"}]}]

    gen_config: Dict[str, Any] = {
        "maxOutputTokens": max_tokens or settings.default_max_output_tokens,
        "temperature": 0.2 if json_mode else temperature,
    }
    if json_mode:
        gen_config["responseMimeType"] = "application/json"

    payload: Dict[str, Any] = {
        "contents": gemini_contents,
        "generationConfig": gen_config,
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    return payload, system_instruction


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
        resp.status_code == 400 and any(p in body_lower for p in _GEMINI_CONTEXT_PATTERNS)
    ):
        error_cls = ContextLengthExceededError
    else:
        error_cls = _STATUS_ERRORS.get(resp.status_code, ProviderUnavailableError)
    retry_s = _parse_retry_after(resp, body)
    return error_cls(
        f"Gemini API ({model.endpoint_model}): HTTP {resp.status_code} - {body}",
        status_code=resp.status_code,
        retry_after_s=retry_s,
    )


class GeminiAdapter(LLMAdapter):
    """Adapter for Google Gemini models via Generative Language v1beta REST API with persistent connection pooling."""
    provider = "gemini"

    def __init__(self, client: Optional[httpx.AsyncClient] = None):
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
                timeout=max(30.0, settings.request_timeout_seconds),
                connect=5.0,
                read=max(30.0, settings.request_timeout_seconds),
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
        return self._last_result

    def supports_streaming(self) -> bool:
        return True

    async def _execute_generate(
        self,
        model: "ModelSpec",
        endpoint_model: str,
        messages: List[ChatMessage],
        json_mode: bool = False,
        **kwargs: Any,
    ) -> LLMResult:
        max_tokens = kwargs.get("max_tokens")
        payload, _ = _to_gemini_payload(messages, max_tokens=max_tokens, json_mode=json_mode)
        base = (model.base_url or "").rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{endpoint_model}:generateContent"
        headers = _build_headers(model)

        client = self._get_client()
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            msg = str(exc).strip()
            raise ProviderTimeoutError(f"Gemini timed out: {msg or 'read timeout'}") from exc
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(f"Gemini unreachable: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Gemini request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            raise _error_from_response(model, resp)

        try:
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise InvalidResponseError("No candidates in Gemini response")

            content_obj = candidates[0].get("content", {})
            parts = content_obj.get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()

            usage = data.get("usageMetadata", {})
            input_tokens = usage.get("promptTokenCount", 0)
            output_tokens = usage.get("candidatesTokenCount", 0)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise InvalidResponseError(
                f"Gemini returned unparseable JSON: {resp.text[:200]}"
            ) from exc

        usage_source = "provider" if (input_tokens or output_tokens) else "unavailable"
        result = LLMResult(
            content=text,
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_in=input_tokens,
            tokens_out=output_tokens,
            latency_ms=latency_ms,
            model_id=model.model_id,
            raw_response=data,
            usage_source=usage_source,
            ttft_ms=latency_ms,
        )
        self._last_result = result
        return result

    async def generate(
        self,
        model: "ModelSpec",
        messages: List[ChatMessage],
        json_mode: bool = False,
        **kwargs: Any,
    ) -> LLMResult:
        try:
            return await self._execute_generate(
                model, model.endpoint_model, messages, json_mode=json_mode, **kwargs
            )
        except (RateLimitError, InvalidApiKeyError):
            # API key exhausted or invalid - immediately raise for cross-provider fallback
            raise
        except (ProviderUnavailableError, ModelUnavailableError, ProviderTimeoutError):
            fallback = getattr(model, "fallback_model", None)
            if not fallback and model.endpoint_model == "gemini-3.8-flash":
                fallback = "gemini-3.5-flash"
            if fallback and fallback != model.endpoint_model:
                return await self._execute_generate(
                    model, fallback, messages, json_mode=json_mode, **kwargs
                )
            raise

    async def _execute_stream(
        self,
        model: "ModelSpec",
        endpoint_model: str,
        messages: List[ChatMessage],
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        max_tokens = kwargs.get("max_tokens")
        payload, _ = _to_gemini_payload(messages, max_tokens=max_tokens)
        base = (model.base_url or "").rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{endpoint_model}:streamGenerateContent?alt=sse"
        headers = _build_headers(model)

        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        full_text_parts: List[str] = []
        usage: Dict[str, Any] = {}

        client = self._get_client()
        try:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code != 200:
                        await resp.aread()
                        raise _error_from_response(model, resp)

                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue

                        data_str = line[len("data:"):].strip()
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        candidates = chunk.get("candidates", [])
                        if candidates:
                            content_obj = candidates[0].get("content", {})
                            parts = content_obj.get("parts", [])
                            for p in parts:
                                piece = p.get("text", "")
                                if piece:
                                    if ttft_ms is None:
                                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                                    full_text_parts.append(piece)
                                    yield StreamChunk(text=piece, raw_chunk=chunk)

                        if "usageMetadata" in chunk and chunk["usageMetadata"]:
                            usage = chunk["usageMetadata"]

        except (httpx.HTTPError, ProviderUnavailableError, ProviderTimeoutError):
            if not full_text_parts:
                raise
            res = await self.generate(model, messages, **kwargs)
            already_sent = "".join(full_text_parts)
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
            )
            return

        total_latency_ms = (time.perf_counter() - t0) * 1000.0
        final_text = "".join(full_text_parts)
        has_usage = bool(usage.get("promptTokenCount") or usage.get("candidatesTokenCount"))
        input_tokens = usage.get("promptTokenCount") if has_usage else None
        output_tokens = usage.get("candidatesTokenCount") if has_usage else None
        usage_source = "provider" if has_usage else "unavailable"

        result = LLMResult(
            content=final_text,
            text=final_text,
            input_tokens=input_tokens or 0,
            output_tokens=output_tokens or 0,
            tokens_in=input_tokens or 0,
            tokens_out=output_tokens or 0,
            latency_ms=total_latency_ms,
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
            ttft_ms=ttft_ms or total_latency_ms,
        )

    async def stream_chunks(
        self,
        model: "ModelSpec",
        messages: List[ChatMessage],
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream chunks via Gemini streamGenerateContent SSE endpoint with resilient fallback."""
        try:
            async for chunk in self._execute_stream(model, model.endpoint_model, messages, **kwargs):
                yield chunk
        except (RateLimitError, InvalidApiKeyError):
            # API key exhausted or invalid - immediately raise for cross-provider fallback
            raise
        except (ProviderUnavailableError, ModelUnavailableError, ProviderTimeoutError):
            fallback = getattr(model, "fallback_model", None)
            if not fallback and model.endpoint_model == "gemini-3.8-flash":
                fallback = "gemini-3.5-flash"
            if fallback and fallback != model.endpoint_model:
                async for chunk in self._execute_stream(model, fallback, messages, **kwargs):
                    yield chunk
            else:
                raise

    async def stream(
        self,
        model: "ModelSpec",
        messages: List[ChatMessage],
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream plain text deltas."""
        async for chunk in self.stream_chunks(model, messages, **kwargs):
            if chunk.text:
                yield chunk.text