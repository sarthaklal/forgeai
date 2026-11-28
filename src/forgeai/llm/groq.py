"""Groq provider – OpenAI-compatible hosted API via HTTPX."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

import httpx

from forgeai.llm.base import (
    LLMClient,
    LLMError,
    LLMUsage,
    ModelNotAvailableError,
    QuotaExhaustedError,
    RateLimitError,
)

GROQ_BASE = "https://api.groq.com/openai/v1"


class GroqClient(LLMClient):
    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: str = GROQ_BASE,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise ModelNotAvailableError(
                "GROQ_API_KEY not set. Export it or use --profile ollama."
            )
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GroqClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        json_schema: Optional[dict[str, Any]] = None,
        reasoning_effort: str = "low",
        role: str = "unknown",
    ) -> tuple[str, LLMUsage]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_schema is not None:
            payload["response_format"] = {"type": "json_object"}
            if not any("json" in m.get("content", "").lower() for m in messages):
                payload["messages"] = list(messages) + [
                    {"role": "system", "content": "Respond with valid JSON only."}
                ]
        if reasoning_effort and reasoning_effort != "none":
            payload["reasoning_effort"] = reasoning_effort

        t0 = time.perf_counter()
        resp = None
        for attempt in range(8):
            try:
                resp = self._client.post(f"{self.base_url}/chat/completions", json=payload)
            except httpx.ConnectError as e:
                raise ModelNotAvailableError(f"Cannot connect to Groq: {e}") from e
            if resp.status_code == 429 and attempt < 7:
                retry_after = min(float(resp.headers.get("retry-after", 15)) + 1.0, 60.0)
                time.sleep(retry_after)
                continue
            break

        elapsed = time.perf_counter() - t0

        if resp.status_code == 429:
            retry_after = float(resp.headers.get("retry-after", 60))
            raise RateLimitError(
                f"Groq 429 on {self.model}. retry-after={retry_after}s",
                retry_after=retry_after,
            )
        if resp.status_code == 403:
            raise QuotaExhaustedError(f"Groq 403 on {self.model}: {resp.text[:200]}")
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise LLMError(
                f"Groq HTTP {e.response.status_code}: {e.response.text[:200]}"
            ) from e

        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""

        usage_data = data.get("usage", {})
        pt = usage_data.get("prompt_tokens", 0)
        ct = usage_data.get("completion_tokens", 0)
        rt = usage_data.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
        usage = LLMUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            reasoning_tokens=rt,
            total_tokens=pt + ct,
            latency_s=elapsed,
            provider="groq",
            model=self.model,
            role=role,
        )
        return content, usage

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get(f"{self.base_url}/models", timeout=10.0)
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            return []
