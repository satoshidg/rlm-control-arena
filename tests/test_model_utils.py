"""Tests for model_utils module."""

import pytest

from src.utils.model_utils import parse_model_spec, resolve_rlm_backend


class TestParseModelSpec:
    def test_simple_provider_model(self):
        provider, model = parse_model_spec("openai/gpt-4o")
        assert provider == "openai"
        assert model == "gpt-4o"

    def test_nested_provider_model(self):
        provider, model = parse_model_spec("openrouter/anthropic/claude-sonnet-4.5")
        assert provider == "openrouter"
        assert model == "anthropic/claude-sonnet-4.5"

    def test_mock_model(self):
        provider, model = parse_model_spec("mockllm/model")
        assert provider == "mockllm"
        assert model == "model"

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="provider/model"):
            parse_model_spec("just-a-model-name")


class TestResolveRlmBackend:
    def test_openai(self):
        spec = resolve_rlm_backend("openai/gpt-4o")
        assert spec.backend == "openai"
        assert spec.backend_kwargs["model_name"] == "gpt-4o"

    def test_anthropic(self):
        spec = resolve_rlm_backend("anthropic/claude-sonnet-4-6")
        assert spec.backend == "anthropic"
        assert spec.backend_kwargs["model_name"] == "claude-sonnet-4-6"

    def test_openrouter(self):
        spec = resolve_rlm_backend("openrouter/anthropic/claude-sonnet-4.5")
        assert spec.backend == "openrouter"
        assert spec.backend_kwargs["model_name"] == "anthropic/claude-sonnet-4.5"

    def test_unknown_provider_falls_back_to_litellm(self):
        spec = resolve_rlm_backend("custom_provider/some-model")
        assert spec.backend == "litellm"

    def test_mock_maps_to_openai(self):
        spec = resolve_rlm_backend("mockllm/model")
        assert spec.backend == "openai"
