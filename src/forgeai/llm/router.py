"""ModelRouter – loads models.yaml, enforces family conflicts, returns clients."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .base import LLMClient, LLMError
from .ollama import OllamaClient
from .groq import GroqClient
from .fake import FakeClient


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MODELS_YAML = Path(__file__).parent.parent.parent.parent / "models.yaml"
# Fallback: look in cwd
if not _MODELS_YAML.exists():
    _MODELS_YAML = Path("models.yaml")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# ModelRouter
# ---------------------------------------------------------------------------

class FamilyConflictError(LLMError):
    """Raised when judge and runtime share the same model family."""


class ModelRouter:
    """Route LLM requests to the right provider/model based on role.

    Loads ``models.yaml`` from the project root.  Instantiates one client per
    provider per router lifetime (cached).  Validates family-conflict rules
    before first use.
    """

    def __init__(self, profile: str = "ollama", models_path: Path | None = None):
        self.profile = profile
        path = models_path or _MODELS_YAML
        cfg = _load_yaml(path)

        self._global: dict[str, Any] = cfg.get("global", {})
        profiles: dict[str, Any] = cfg.get("profiles", {})

        if profile not in profiles:
            available = list(profiles.keys())
            raise ValueError(
                f"Profile '{profile}' not found in models.yaml. Available: {available}"
            )

        self._profile_cfg: dict[str, Any] = profiles[profile]
        self._roles: dict[str, Any] = self._profile_cfg.get("roles", {})
        self._families: dict[str, str] = cfg.get("model_families", {})
        self._clients: dict[str, LLMClient] = {}

        self.validate_families()

    # ------------------------------------------------------------------
    # Family conflict validation
    # ------------------------------------------------------------------

    def _family_of(self, model: str) -> str:
        """Return the family name for *model*, defaulting to the model name itself."""
        return self._families.get(model, model)

    def validate_families(self) -> None:
        """Raise FamilyConflictError if forbidden role pairs share a family."""
        conflict_pairs = [
            ("judge", "runtime"),
            ("eval_verify", "eval_gen"),
        ]
        for role_a, role_b in conflict_pairs:
            cfg_a = self._roles.get(role_a)
            cfg_b = self._roles.get(role_b)
            if cfg_a is None or cfg_b is None:
                continue  # optional role absent – skip check
            m_a = cfg_a.get("model", "")
            m_b = cfg_b.get("model", "")
            if m_a and m_b and self._family_of(m_a) == self._family_of(m_b):
                raise FamilyConflictError(
                    f"Family conflict: roles '{role_a}' and '{role_b}' both use "
                    f"family '{self._family_of(m_a)}' (models: {m_a!r}, {m_b!r}). "
                    "Assign different model families to these roles in models.yaml."
                )

    # ------------------------------------------------------------------
    # Role metadata accessors
    # ------------------------------------------------------------------

    def get_model(self, role: str) -> str:
        role_cfg = self._roles.get(role)
        if role_cfg is None:
            raise KeyError(f"Role '{role}' not defined for profile '{self.profile}'")
        return role_cfg["model"]

    def get_reasoning_effort(self, role: str) -> str | None:
        role_cfg = self._roles.get(role, {})
        return role_cfg.get("reasoning_effort")

    def get_max_tokens(self, role: str) -> int:
        role_cfg = self._roles.get(role, {})
        return role_cfg.get("max_tokens", self._global.get("default_max_tokens", 2048))

    def get_temperature(self, role: str) -> float:
        role_cfg = self._roles.get(role, {})
        return role_cfg.get("temperature", self._global.get("default_temperature", 0.2))

    # ------------------------------------------------------------------
    # Client factory (cached per provider)
    # ------------------------------------------------------------------

    def _make_client(self, provider: str) -> LLMClient:
        if provider == "ollama":
            base_url = self._profile_cfg.get("base_url", "http://localhost:11434")
            return OllamaClient(base_url=base_url)
        elif provider == "groq":
            api_key = os.environ.get("GROQ_API_KEY", "")
            base_url = self._profile_cfg.get("base_url", "https://api.groq.com/openai/v1")
            return GroqClient(api_key=api_key, base_url=base_url)
        elif provider == "fake":
            return FakeClient()
        else:
            raise ValueError(f"Unknown provider: {provider!r}")

    def get_client(self, role: str) -> LLMClient:
        """Return (cached) LLMClient for the given role."""
        provider = self._profile_cfg.get("provider", "ollama")
        if provider not in self._clients:
            self._clients[provider] = self._make_client(provider)
        return self._clients[provider]

    # ------------------------------------------------------------------
    # Convenience: complete with correct model for a role
    # ------------------------------------------------------------------

    def complete(
        self,
        role: str,
        messages: list[dict],
        response_format: dict | None = None,
        **kwargs,
    ) -> str:
        client = self.get_client(role)
        model = self.get_model(role)
        max_tokens = self.get_max_tokens(role)
        temperature = self.get_temperature(role)
        reasoning_effort = self.get_reasoning_effort(role)

        kw: dict = dict(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if reasoning_effort is not None:
            kw["reasoning_effort"] = reasoning_effort
        if response_format is not None:
            kw["response_format"] = response_format
        kw.update(kwargs)

        return client.complete(**kw)
