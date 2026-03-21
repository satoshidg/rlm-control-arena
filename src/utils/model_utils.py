"""Utilities for mapping inspect-ai model specs to RLM backend configuration."""

from __future__ import annotations

from dataclasses import dataclass

# Mapping from inspect-ai provider prefixes to RLM backend names.
_PROVIDER_TO_BACKEND: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "gemini",
    "gemini": "gemini",
    "azure": "azure_openai",
    "openrouter": "openrouter",
    "vllm": "vllm",
    "litellm": "litellm",
    "mockllm": "openai",  # mock falls back to openai backend (won't make real calls)
}


@dataclass(frozen=True)
class RLMBackendSpec:
    """Resolved RLM backend configuration."""

    backend: str
    backend_kwargs: dict


def parse_model_spec(model_str: str) -> tuple[str, str]:
    """Parse an inspect-ai model string into (provider, model_name).

    Handles formats like:
        "openai/gpt-4o"
        "openrouter/anthropic/claude-sonnet-4.5"
        "mockllm/model"

    Returns:
        Tuple of (provider, model_name) where provider is the first segment
        and model_name is everything after it.
    """
    parts = model_str.split("/", maxsplit=1)
    if len(parts) < 2:
        raise ValueError(
            f"Model string must be in 'provider/model' format, got: {model_str!r}"
        )
    return parts[0], parts[1]


def resolve_rlm_backend(model_str: str) -> RLMBackendSpec:
    """Convert an inspect-ai model string to an RLM backend spec.

    Args:
        model_str: inspect-ai format model string (e.g. "openai/gpt-4o",
                   "openrouter/anthropic/claude-sonnet-4.5").

    Returns:
        RLMBackendSpec with backend name and kwargs suitable for ``RLM()``.
    """
    provider, model_name = parse_model_spec(model_str)

    backend = _PROVIDER_TO_BACKEND.get(provider)
    if backend is None:
        # Fall back to litellm as a universal gateway
        backend = "litellm"

    backend_kwargs: dict = {"model_name": model_name}

    return RLMBackendSpec(backend=backend, backend_kwargs=backend_kwargs)
