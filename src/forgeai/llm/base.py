"""ForgeAI LLM base interface – abstract contract all providers implement."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    pass


class ModelNotAvailableError(LLMError):
    pass


class SchemaValidationError(LLMError):
    pass


class QuotaExhaustedError(LLMError):
    """Raised when daily quota would be exceeded. Triggers paused_quota stop."""
    pass


class RateLimitError(LLMError):
    """Raised on 429; caller should wait and retry."""
    retry_after: float = 60.0

    def __init__(self, msg: str = "", retry_after: float = 60.0) -> None:
        super().__init__(msg)
        self.retry_after = retry_after


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0   # hidden reasoning (counts against quota)
    total_tokens: int = 0
    latency_s: float = 0.0
    provider: str = ""
    model: str = ""
    role: str = ""


class LLMClient(ABC):
    """
    Abstract LLM client. All providers expose the same interface.
    `role` is used for quota tracking and manifest recording.
    """

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        json_schema: Optional[dict[str, Any]] = None,
        reasoning_effort: str = "low",
        role: str = "unknown",
    ) -> tuple[str, LLMUsage]:
        """Return (content_str, usage). Raises LLMError subclasses on failure."""
        ...

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        schema: Type[T],
        *,
        temperature: float = 0.0,
        reasoning_effort: str = "low",
        role: str = "unknown",
        max_repair_attempts: int = 1,
    ) -> tuple[T, LLMUsage]:
        """Parse structured output with up to max_repair_attempts repair calls."""
        import json

        json_schema = schema.model_json_schema()
        content, usage = self.chat(
            messages,
            temperature=temperature,
            json_schema=json_schema,
            reasoning_effort=reasoning_effort,
            role=role,
        )

        for attempt in range(max_repair_attempts + 1):
            try:
                raw = json.loads(content)
                return schema.model_validate(raw), usage
            except Exception as exc:
                if attempt >= max_repair_attempts:
                    raise SchemaValidationError(
                        f"Schema validation failed after {attempt + 1} attempt(s): {exc}\n"
                        f"Raw: {content[:300]}"
                    ) from exc
                repair_messages = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            "Your response was not valid JSON matching the schema. "
                            "Reply with ONLY valid JSON, no markdown, no commentary."
                        ),
                    },
                ]
                content, extra = self.chat(
                    repair_messages,
                    temperature=0.0,
                    json_schema=json_schema,
                    reasoning_effort=reasoning_effort,
                    role=role,
                )
                usage.prompt_tokens += extra.prompt_tokens
                usage.completion_tokens += extra.completion_tokens
                usage.total_tokens += extra.total_tokens

        raise SchemaValidationError("Unreachable")

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        reasoning_effort: str = "low",
        role: str = "unknown",
        max_repair_attempts: int = 1,
    ) -> tuple[T, LLMUsage]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat_structured(
            messages,
            schema,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            role=role,
            max_repair_attempts=max_repair_attempts,
        )

    def benchmark(self, role: str = "benchmark") -> dict[str, float]:
        import time
        t0 = time.perf_counter()
        _, usage = self.chat(
            [{"role": "user", "content": "Say hello in one word."}],
            role=role,
        )
        elapsed = time.perf_counter() - t0
        return {
            "elapsed_s": elapsed,
            "completion_tokens": usage.completion_tokens,
            "tokens_per_second": usage.completion_tokens / max(elapsed, 0.001),
        }
