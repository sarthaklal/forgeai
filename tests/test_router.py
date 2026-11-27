"""Tests for ModelRouter and family-conflict enforcement."""
from pathlib import Path
import pytest

from forgeai.llm.router import FamilyConflictError, ModelRouter


def test_default_ollama_profile_valid():
    router = ModelRouter(profile="ollama")
    assert router.provider == "ollama"
    assert router.get_model("runtime") == "qwen2.5:7b"
    assert router.get_model("judge") == "gemma3:4b"


def test_groq_profile_valid():
    router = ModelRouter(profile="groq")
    assert router.provider == "groq"
    assert router.get_model("runtime") != router.get_model("judge")


def test_family_conflict_raises(tmp_path: Path):
    bad_yaml = tmp_path / "models.yaml"
    bad_yaml.write_text(
        """
profile: ollama
roles:
  runtime:
    model: qwen2.5:7b
  judge:
    model: qwen2.5:3b
model_families:
  "qwen2.5:7b": qwen
  "qwen2.5:3b": qwen
"""
    )
    with pytest.raises(FamilyConflictError):
        ModelRouter(profile="ollama", models_path=bad_yaml)
