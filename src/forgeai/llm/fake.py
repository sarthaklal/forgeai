"""Fake LLM adapter for CI and unit tests – no network required."""
from __future__ import annotations

import json
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

from forgeai.llm.base import LLMClient, LLMUsage, SchemaValidationError

T = TypeVar("T", bound=BaseModel)


class FakeClient(LLMClient):
    """
    Returns pre-programmed responses. Use in tests:
        client = FakeClient(responses={"intake": '{"scope": "test", ...}'})
    If role not found, falls back to `default`.
    """

    def __init__(
        self,
        responses: Optional[dict[str, str]] = None,
        default: str = '{"status": "answered", "answer": "test answer", "citations": []}',
    ) -> None:
        self._responses = responses or {}
        self._default = default
        self.call_log: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        json_schema: Optional[dict[str, Any]] = None,
        reasoning_effort: str = "low",
        role: str = "unknown",
    ) -> tuple[str, LLMUsage]:
        content = self._responses.get(role, self._default)
        usage = LLMUsage(
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            latency_s=0.001,
            provider="fake",
            model="fake",
            role=role,
        )
        self.call_log.append({"role": role, "content": content})
        return content, usage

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
        content, usage = self.chat(messages, role=role)
        try:
            return schema.model_validate(json.loads(content)), usage
        except Exception as exc:
            raise SchemaValidationError(f"FakeClient: {exc}\nContent: {content}") from exc
