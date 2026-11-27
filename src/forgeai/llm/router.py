"""ModelRouter – loads models.yaml, enforces family conflicts, returns LLMClient instances."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

import yaml
from pydantic import BaseModel

from .base import LLMClient, LLMError, LLMUsage
from .fake import FakeClient
from .groq import GroqClient
from .ollama import OllamaClient

T = TypeVar("T", bound=BaseModel)

_DEFAULT_MODELS_YAML = Path(__file__).resolve().parent.parent.parent.parent / "models.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as fh:
        return yaml.safe_load(fh) or {}


class FamilyConflictError(LLMError):
    """Raised when judge/runtime or eval_verify/eval_gen share the same model family."""


class ModelRouter:
    """Route LLM requests to Ollama, Groq, or Fake clients based on role in models.yaml."""

    def __init__(self, profile: Optional[str] = None, models_path: Optional[Path] = None) -> None:
        path = models_path or (_DEFAULT_MODELS_YAML if _DEFAULT_MODELS_YAML.exists() else Path("models.yaml"))
        cfg = _load_yaml(path)

        self.profile = profile or cfg.get("profile", "ollama")
        if self.profile == "groq":
            self._roles: dict[str, Any] = cfg.get("groq_roles", {})
            self.provider = "groq"
        elif self.profile == "ollama":
            self._roles = cfg.get("roles", {})
            self.provider = "ollama"
        elif self.profile == "fake":
            self._roles = cfg.get("roles", {})
            self.provider = "fake"
        else:
            raise ValueError(f"Unknown profile '{self.profile}'. Expected 'ollama', 'groq', or 'fake'.")

        self._families: dict[str, str] = cfg.get("model_families", {})
        self.groq_limits: dict[str, Any] = cfg.get("groq_limits", {})
        self._clients: dict[str, LLMClient] = {}
        self.token_usage: dict[str, int] = {}

        self.validate_families()

    def _family_of(self, model: str) -> str:
        return self._families.get(model, model)

    def validate_families(self) -> None:
        for role_a, role_b in [("judge", "runtime"), ("eval_verify", "eval_gen")]:
            cfg_a = self._roles.get(role_a)
            cfg_b = self._roles.get(role_b)
            if not cfg_a or not cfg_b:
                continue
            m_a = cfg_a.get("model", "")
            m_b = cfg_b.get("model", "")
            if m_a and m_b and self._family_of(m_a) == self._family_of(m_b):
                raise FamilyConflictError(
                    f"Family conflict: roles '{role_a}' and '{role_b}' both use "
                    f"family '{self._family_of(m_a)}' (models: {m_a!r}, {m_b!r})."
                )

    def get_model(self, role: str) -> str:
        if role not in self._roles:
            raise KeyError(f"Role '{role}' not defined for profile '{self.profile}'")
        return self._roles[role]["model"]

    def get_reasoning_effort(self, role: str) -> str:
        return self._roles.get(role, {}).get("reasoning_effort", "low")

    def get_client(self, role: str) -> LLMClient:
        model = self.get_model(role)
        cache_key = f"{self.provider}:{model}"
        if cache_key not in self._clients:
            if self.provider == "ollama":
                self._clients[cache_key] = OllamaClient(model=model)
            elif self.provider == "groq":
                self._clients[cache_key] = GroqClient(model=model, api_key=os.environ.get("GROQ_API_KEY"))
            else:
                self._clients[cache_key] = FakeClient()
        return self._clients[cache_key]

    def record_usage(self, role: str, usage: LLMUsage) -> None:
        self.token_usage[role] = self.token_usage.get(role, 0) + usage.total_tokens

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        client = self.get_client(role)
        effort = self.get_reasoning_effort(role)
        content, usage = client.chat(
            messages,
            temperature=temperature,
            json_schema=json_schema,
            reasoning_effort=effort,
            role=role,
        )
        self.record_usage(role, usage)
        return content

    def chat_structured(
        self,
        role: str,
        messages: list[dict[str, str]],
        schema: Type[T],
        *,
        temperature: float = 0.0,
        max_repair_attempts: int = 1,
    ) -> T:
        client = self.get_client(role)
        effort = self.get_reasoning_effort(role)
        result, usage = client.chat_structured(
            messages,
            schema,
            temperature=temperature,
            reasoning_effort=effort,
            role=role,
            max_repair_attempts=max_repair_attempts,
        )
        self.record_usage(role, usage)
        return result
