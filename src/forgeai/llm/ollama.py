"""Ollama provider – local inference via HTTPX."""
from __future__ import annotations

import json
import time
from typing import Any, Optional

import httpx

from forgeai.llm.base import (
    LLMClient,
    LLMError,
    LLMUsage,
    ModelNotAvailableError,
    SchemaValidationError,
)

OLLAMA_BASE = "http://localhost:11434"
DEFAULT_TIMEOUT = 180.0


class OllamaClient(LLMClient):
    def __init__(
        self,
        model: str,
        base_url: str = OLLAMA_BASE,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        json_schema: Optional[dict[str, Any]] = None,
        reasoning_effort: str = "low",   # Ollama ignores this
        role: str = "unknown",
    ) -> tuple[str, LLMUsage]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_schema is not None:
            payload["format"] = json_schema

        t0 = time.perf_counter()
        try:
            resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.ConnectError as e:
            raise ModelNotAvailableError(
                f"Cannot connect to Ollama at {self.base_url}: {e}"
            ) from e
        except httpx.HTTPStatusError as e:
            raise LLMError(
                f"Ollama HTTP {e.response.status_code}: {e.response.text[:200]}"
            ) from e
        elapsed = time.perf_counter() - t0

        data = resp.json()
        content = data.get("message", {}).get("content", "")
        pt = data.get("prompt_eval_count", 0)
        ct = data.get("eval_count", 0)
        usage = LLMUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            latency_s=elapsed,
            provider="ollama",
            model=self.model,
            role=role,
        )
        return content, usage

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except Exception:
            return []

    def model_info(self) -> dict[str, Any]:
        try:
            resp = self._client.post(
                f"{self.base_url}/api/show",
                json={"model": self.model},
                timeout=10.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            return {"error": str(e)}
