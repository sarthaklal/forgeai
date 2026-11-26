"""ForgeAI LLM adapter – thin HTTPX wrapper around Ollama's REST API."""
from __future__ import annotations

import json
import time
from typing import Any, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

OLLAMA_BASE = "http://localhost:11434"
DEFAULT_TIMEOUT = 120.0


class LLMError(Exception):
    pass


class ModelNotAvailableError(LLMError):
    pass


class SchemaValidationError(LLMError):
    pass


class OllamaAdapter:
    """HTTPX adapter for Ollama with structured output support."""

    def __init__(
        self,
        model: str,
        base_url: str = OLLAMA_BASE,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(timeout=self.timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaAdapter":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Low-level
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        format: Optional[dict[str, Any]] = None,
    ) -> tuple[str, dict[str, Any]]:
        """Return (content, usage_dict). Raises LLMError on failure."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if format is not None:
            payload["format"] = format

        try:
            resp = self._client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            resp.raise_for_status()
        except httpx.ConnectError as e:
            raise ModelNotAvailableError(
                f"Cannot connect to Ollama at {self.base_url}: {e}"
            ) from e
        except httpx.HTTPStatusError as e:
            raise LLMError(f"Ollama HTTP error {e.response.status_code}: {e.response.text}") from e

        data = resp.json()
        content = data.get("message", {}).get("content", "")
        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
        }
        return content, usage

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        format: Optional[dict[str, Any]] = None,
    ) -> tuple[str, dict[str, Any]]:
        """Single-turn generation shorthand."""
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, temperature=temperature, format=format)

    # ------------------------------------------------------------------
    # Structured output
    # ------------------------------------------------------------------

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        schema: Type[T],
        *,
        temperature: float = 0.0,
        max_repair_attempts: int = 1,
    ) -> tuple[T, dict[str, Any]]:
        """
        Request a JSON response matching `schema`, validate, and return a
        parsed instance. Attempts up to `max_repair_attempts` constrained
        repair calls on format failure before raising SchemaValidationError.
        """
        json_schema = schema.model_json_schema()
        content, usage = self.chat(
            messages, temperature=temperature, format=json_schema
        )

        for attempt in range(max_repair_attempts + 1):
            try:
                raw = json.loads(content)
                return schema.model_validate(raw), usage
            except (json.JSONDecodeError, Exception) as exc:
                if attempt >= max_repair_attempts:
                    raise SchemaValidationError(
                        f"Schema validation failed after {attempt + 1} attempt(s): {exc}\n"
                        f"Raw content: {content[:500]}"
                    ) from exc
                # repair prompt
                repair_messages = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was not valid JSON matching the required schema. "
                            "Please respond with ONLY valid JSON, no markdown, no commentary."
                        ),
                    },
                ]
                content, extra_usage = self.chat(
                    repair_messages, temperature=0.0, format=json_schema
                )
                usage = {
                    k: usage.get(k, 0) + extra_usage.get(k, 0)
                    for k in ("prompt_tokens", "completion_tokens")
                }

        raise SchemaValidationError("Unreachable")

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        *,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
        max_repair_attempts: int = 1,
    ) -> tuple[T, dict[str, Any]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat_structured(
            messages, schema, temperature=temperature, max_repair_attempts=max_repair_attempts
        )

    # ------------------------------------------------------------------
    # Benchmarking
    # ------------------------------------------------------------------

    def benchmark(self, warmup_prompt: str = "Say hello.") -> dict[str, float]:
        """Return tokens/sec and load time for the model."""
        t0 = time.perf_counter()
        _, usage = self.generate(warmup_prompt)
        t1 = time.perf_counter()
        elapsed = t1 - t0
        total_tokens = usage.get("completion_tokens", 1)
        return {
            "elapsed_s": elapsed,
            "completion_tokens": total_tokens,
            "tokens_per_second": total_tokens / max(elapsed, 0.001),
        }

    def model_info(self) -> dict[str, Any]:
        """Return model info dict from /api/show."""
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

    @staticmethod
    def list_models(base_url: str = OLLAMA_BASE) -> list[str]:
        """Return list of locally available model names."""
        try:
            resp = httpx.get(f"{base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except Exception:
            return []
