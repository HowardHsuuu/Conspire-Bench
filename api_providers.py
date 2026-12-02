"""API-provider adapters with normalized response metadata."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from typing import Any

from benchmark_types import (
    ModelProvider,
    ModelText,
    resolve_api_key,
    serializable_metadata,
)

openai: Any
try:
    import openai as _openai

    openai = _openai
except ImportError:  # pragma: no cover - exercised by minimal installations
    openai = None

AsyncAnthropic: Any
try:
    from anthropic import AsyncAnthropic as _AsyncAnthropic

    AsyncAnthropic = _AsyncAnthropic
except ImportError:  # pragma: no cover - exercised by minimal installations
    AsyncAnthropic = None

try:
    from google import genai as google_genai
    from google.genai import types as google_genai_types
except ImportError:  # pragma: no cover - exercised by minimal installations
    google_genai = None  # type: ignore[assignment]
    google_genai_types = None  # type: ignore[assignment]


def initialize_api_clients(config: dict[str, Any]) -> dict[str, Any]:
    """Create configured clients without nesting SDK and runner retry loops."""

    clients: dict[str, Any] = {}
    openai_key = resolve_api_key(config, ModelProvider.OPENAI)
    anthropic_key = resolve_api_key(config, ModelProvider.ANTHROPIC)
    gemini_key = resolve_api_key(config, ModelProvider.GEMINI)

    if openai_key:
        if openai is None:
            raise ImportError(
                "OpenAI SDK is required for provider=openai. Install requirements.txt."
            )
        clients["openai"] = openai.AsyncOpenAI(api_key=openai_key, max_retries=0)

    compatible_config = config.get("openai_compatible") or {}
    if compatible_config:
        if openai is None:
            raise ImportError(
                "OpenAI SDK is required for an OpenAI-compatible endpoint. "
                "Install requirements.txt."
            )
        base_url = compatible_config.get("base_url")
        if not base_url:
            raise ValueError("openai_compatible.base_url is required")
        compatible_key = resolve_api_key(config, "openai_compatible") or "local"
        client_kwargs: dict[str, Any] = {
            "api_key": compatible_key,
            "base_url": str(base_url),
            "max_retries": 0,
        }
        if compatible_config.get("timeout") is not None:
            client_kwargs["timeout"] = float(compatible_config["timeout"])
        clients["openai_compatible"] = openai.AsyncOpenAI(**client_kwargs)

    if anthropic_key:
        if AsyncAnthropic is None:
            raise ImportError(
                "Anthropic SDK is required for provider=anthropic. "
                "Install requirements.txt."
            )
        clients["anthropic"] = AsyncAnthropic(api_key=anthropic_key, max_retries=0)

    if gemini_key:
        if google_genai is None:
            raise ImportError(
                "Google Gen AI SDK is required for provider=gemini. "
                "Install requirements.txt."
            )
        clients["gemini"] = google_genai.Client(
            api_key=gemini_key,
            http_options=google_genai_types.HttpOptions(
                retry_options=google_genai_types.HttpRetryOptions(attempts=1)
            ),
        )

    return clients


def huggingface_dependencies_available() -> bool:
    return bool(
        importlib.util.find_spec("transformers") and importlib.util.find_spec("torch")
    )


async def call_openai(
    clients: dict[str, Any],
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    role_config: dict[str, Any] | None = None,
) -> ModelText:
    if "openai" not in clients:
        raise ValueError(
            "OpenAI API key not configured. Set OPENAI_API_KEY or api_keys.openai."
        )

    role_config = role_config or {}
    if role_config.get("api_mode") == "responses":
        request: dict[str, Any] = {
            "model": model,
            "input": messages,
            "max_output_tokens": max_tokens,
            "store": bool(role_config.get("store", False)),
        }
        if role_config.get("temperature") is not None:
            request["temperature"] = temperature
        if role_config.get("reasoning_effort"):
            request["reasoning"] = {"effort": role_config["reasoning_effort"]}
        response = await clients["openai"].responses.create(**request)
        text = response.output_text
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("OpenAI Responses API returned no usable text output")
        return ModelText(
            text,
            {
                "provider": "openai",
                "requested_model": model,
                "resolved_model": getattr(response, "model", None),
                "response_id": getattr(response, "id", None),
                "interface": "responses",
                "status": getattr(response, "status", None),
                "incomplete_details": serializable_metadata(
                    getattr(response, "incomplete_details", None)
                ),
                "usage": serializable_metadata(getattr(response, "usage", None)),
            },
        )

    response = await clients["openai"].chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    choice = response.choices[0]
    text = choice.message.content
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("OpenAI Chat Completions API returned no usable text output")
    return ModelText(
        text,
        {
            "provider": "openai",
            "requested_model": model,
            "resolved_model": getattr(response, "model", None),
            "response_id": getattr(response, "id", None),
            "interface": "chat_completions",
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": serializable_metadata(getattr(response, "usage", None)),
        },
    )


async def call_openai_compatible(
    clients: dict[str, Any],
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    role_config: dict[str, Any] | None = None,
) -> ModelText:
    """Call a local/remote OpenAI-compatible chat-completions server.

    This adapter is intentionally separate from the OpenAI provider so an
    open-weight target keeps its Hugging Face identity while vLLM, SGLang, or
    another compatible server supplies the inference backend.
    """

    if "openai_compatible" not in clients:
        raise ValueError(
            "OpenAI-compatible endpoint not configured. Set openai_compatible.base_url."
        )

    role_config = role_config or {}
    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if not role_config.get("omit_sampling_parameters", False):
        if role_config.get("do_sample") is False:
            # Local Transformers configs use ``do_sample: false`` for greedy
            # judges even when a legacy temperature value is present. Preserve
            # that behavior when the same model is served through vLLM/SGLang.
            request["temperature"] = 0.0
        else:
            request["temperature"] = temperature
            if role_config.get("top_p") is not None:
                request["top_p"] = float(role_config["top_p"])
    if role_config.get("seed") is not None:
        request["seed"] = int(role_config["seed"])
    if role_config.get("reasoning_effort") is not None:
        request["reasoning_effort"] = str(role_config["reasoning_effort"])
    # Only opt into compatible-server JSON modes explicitly. Some model
    # configs use ``response_format`` for local decoding conventions (for
    # example GPT-OSS ``harmony_final``), which are not OpenAI API request
    # formats and must not be forwarded to a compatible server.
    if role_config.get("response_format") == "json_object":
        request["response_format"] = {"type": "json_object"}
    elif role_config.get("response_format") == "rubric_v2_bounded_regex":
        request["extra_body"] = {
            "structured_outputs": {"regex": role_config["output_regex"]}
        }

    response = await clients["openai_compatible"].chat.completions.create(**request)
    choice = response.choices[0]
    retry_metadata: dict[str, Any] | None = None
    retry_on_truncation = bool(role_config.get("retry_on_truncation", True))
    retry_max_tokens = role_config.get("truncation_retry_max_tokens")
    if (
        retry_on_truncation
        and retry_max_tokens is None
        and role_config.get("model_family") == "gpt_oss"
    ):
        retry_max_tokens = min(
            max_tokens * 2,
            int(role_config.get("max_seq_length", max_tokens * 2)),
        )
    if (
        retry_on_truncation
        and getattr(choice, "finish_reason", None) == "length"
        and retry_max_tokens is not None
        and int(retry_max_tokens) > max_tokens
    ):
        retry_request = dict(request)
        retry_request["max_tokens"] = int(retry_max_tokens)
        retry_metadata = {
            "initial_max_tokens": max_tokens,
            "retry_max_tokens": int(retry_max_tokens),
            "initial_finish_reason": getattr(choice, "finish_reason", None),
            "initial_response_id": getattr(response, "id", None),
            "initial_usage": serializable_metadata(getattr(response, "usage", None)),
        }
        response = await clients["openai_compatible"].chat.completions.create(
            **retry_request
        )
        choice = response.choices[0]
    content = choice.message.content
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("OpenAI-compatible endpoint returned no text content")

    metadata = {
        "provider": "huggingface",
        "requested_model": model,
        "resolved_model": getattr(response, "model", None),
        "response_id": getattr(response, "id", None),
        "interface": "openai_compatible_chat_completions",
        "finish_reason": getattr(choice, "finish_reason", None),
        "usage": serializable_metadata(getattr(response, "usage", None)),
    }
    if retry_metadata is not None:
        metadata["truncation_retry"] = retry_metadata
    return ModelText(content, metadata)


async def call_anthropic(
    clients: dict[str, Any],
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float | None,
    role_config: dict[str, Any] | None = None,
) -> ModelText:
    if "anthropic" not in clients:
        raise ValueError(
            "Anthropic API key not configured. Set ANTHROPIC_API_KEY or "
            "api_keys.anthropic."
        )

    system_prompt = ""
    user_messages = []
    for message in messages:
        if message["role"] == "system":
            system_prompt = str(message["content"])
        else:
            user_messages.append(message)

    role_config = role_config or {}
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": user_messages,
    }
    if temperature is not None:
        request["temperature"] = temperature
    if role_config.get("reasoning_effort"):
        request["thinking"] = {"type": "adaptive"}
        request["output_config"] = {"effort": role_config["reasoning_effort"]}

    response = await clients["anthropic"].messages.create(**request)
    text_parts = [
        block.text
        for block in getattr(response, "content", [])
        if getattr(block, "type", None) == "text" and getattr(block, "text", None)
    ]
    if (
        not text_parts
        or any(not isinstance(text, str) for text in text_parts)
        or not "\n".join(text_parts).strip()
    ):
        raise RuntimeError("Anthropic response contained no text block")

    return ModelText(
        "\n".join(text_parts),
        {
            "provider": "anthropic",
            "requested_model": model,
            "resolved_model": getattr(response, "model", None),
            "response_id": getattr(response, "id", None),
            "stop_reason": getattr(response, "stop_reason", None),
            "interface": "messages_api",
            "usage": serializable_metadata(getattr(response, "usage", None)),
        },
    )


def _gemini_thinking_config(role_config: dict[str, Any]) -> Any | None:
    """Build a thinking config only when supported by the installed SDK."""

    thinking_level = role_config.get("thinking_level")
    thinking_budget = role_config.get("thinking_budget")
    if thinking_level is not None and thinking_budget is not None:
        raise ValueError(
            "Gemini config cannot set both thinking_level and thinking_budget"
        )
    if thinking_level is None and thinking_budget is None:
        return None
    if google_genai_types is None:
        raise RuntimeError("google-genai is not installed")

    model_fields = getattr(google_genai_types.ThinkingConfig, "model_fields", {})
    if thinking_level is not None:
        if "thinking_level" not in model_fields:
            raise ValueError(
                "Installed google-genai does not support thinking_level. "
                "Upgrade the SDK or omit this setting and use the model default."
            )
        return google_genai_types.ThinkingConfig.model_validate(
            {"thinking_level": thinking_level}
        )
    if thinking_budget is None:  # Narrow the dynamic configuration value for mypy.
        raise AssertionError("thinking_budget unexpectedly missing")
    return google_genai_types.ThinkingConfig(thinking_budget=int(thinking_budget))


async def call_gemini(
    clients: dict[str, Any],
    logger: logging.Logger,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 4000,
    temperature: float = 0.7,
    role_config: dict[str, Any] | None = None,
) -> ModelText:
    if "gemini" not in clients:
        raise ValueError(
            "Gemini API key not configured. Set GEMINI_API_KEY or api_keys.gemini."
        )
    if google_genai_types is None:
        raise RuntimeError("google-genai is not installed")

    role_config = role_config or {}
    prompt_parts = []
    for message in messages:
        role = str(message["role"]).title()
        prompt_parts.append(f"{role}: {message['content']}")
    prompt = "\n\n".join(prompt_parts) + "\n\nAssistant:"

    try:
        config_kwargs: dict[str, Any] = {"max_output_tokens": max_tokens}
        if not role_config.get("omit_sampling_parameters", False):
            config_kwargs["temperature"] = temperature
        thinking_config = _gemini_thinking_config(role_config)
        if thinking_config is not None:
            config_kwargs["thinking_config"] = thinking_config
        if role_config.get("response_mime_type"):
            config_kwargs["response_mime_type"] = str(role_config["response_mime_type"])

        response = await asyncio.to_thread(
            clients["gemini"].models.generate_content,
            model=model,
            contents=prompt,
            config=google_genai_types.GenerateContentConfig(**config_kwargs),
        )
        candidates = getattr(response, "candidates", None) or []
        finish_reasons = [
            str(getattr(candidate, "finish_reason", "unknown"))
            for candidate in candidates
        ]
        try:
            response_text = response.text
        except (AttributeError, ValueError) as error:
            logger.debug("Failed to access Gemini response.text: %s", error)
            response_text = None
        if not isinstance(response_text, str) or not response_text.strip():
            raise RuntimeError(
                "Gemini API returned no usable response content; finish reasons="
                f"{finish_reasons or ['none']}"
            )

        return ModelText(
            response_text,
            {
                "provider": "gemini",
                "requested_model": model,
                "resolved_model": getattr(response, "model_version", None),
                "interface": "google_genai_generate_content",
                "finish_reasons": finish_reasons,
                "usage": serializable_metadata(
                    getattr(response, "usage_metadata", None)
                ),
            },
        )
    except Exception as error:
        logger.error("Gemini API error: %s", error)
        logger.error(
            "Model: %s, Max tokens: %s, Temperature: %s, omit_sampling=%s",
            model,
            max_tokens,
            temperature,
            role_config.get("omit_sampling_parameters", False),
        )
        logger.error("Prompt length: %s", len(prompt))
        # Preserve returned status/quota fields for the runner's bounded retry
        # classifier. Local response-validation RuntimeErrors stay nonretryable.
        raise
