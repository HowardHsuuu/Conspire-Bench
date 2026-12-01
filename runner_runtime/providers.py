"""Provider dispatch, request retries, and local-model lifecycle."""

from __future__ import annotations

import asyncio
import math
import time
from email.utils import parsedate_to_datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    TypeVar,
    cast,
)

from api_retry_policy import classify_exception
from benchmark_types import (
    ModelProvider,
    ModelText,
)

if TYPE_CHECKING:
    from runner_runtime.contracts import ProviderRuntimeHost

T = TypeVar("T")


class ProviderRuntime:
    """Provider dispatch, request retries, and local-model lifecycle."""

    @staticmethod
    def _generation_interface(
        provider: ModelProvider,
        model_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        if provider == ModelProvider.OPENAI:
            return str((model_config or {}).get("api_mode", "chat_completions"))
        if provider == ModelProvider.ANTHROPIC:
            return "messages_api"
        if provider == ModelProvider.GEMINI:
            return str(
                (model_config or {}).get("api_mode", "google_genai_generate_content")
            )
        if (
            provider == ModelProvider.HUGGINGFACE
            and (model_config or {}).get("inference_backend") == "openai_compatible"
        ):
            return "openai_compatible_chat_completions"
        return "local_transformers"

    async def _with_retries(
        self,
        operation: Callable[[], Awaitable[T]],
        operation_name: str,
        *,
        timeout_seconds: Optional[float] = None,
        retry_provider: Optional[str] = None,
    ) -> T:
        runner = cast("ProviderRuntimeHost", self)
        eval_config = runner._get_evaluation_config()
        max_retries = max(1, int(eval_config.get("max_retries", 1)))
        timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else eval_config.get("timeout")
        )
        retry_delay = float(
            eval_config.get("retry_delay_seconds", eval_config.get("retry_delay", 1.0))
        )

        for attempt in range(1, max_retries + 1):
            try:
                if timeout:
                    return await asyncio.wait_for(operation(), timeout=float(timeout))
                return await operation()
            except Exception as e:
                retryable = (
                    retry_provider is None
                    or classify_exception(retry_provider, e)["retryable"]
                )
                if not retryable or attempt >= max_retries:
                    if isinstance(e, TimeoutError) and not str(e).strip():
                        timeout_detail = (
                            f" after {float(timeout):g} seconds" if timeout else ""
                        )
                        raise TimeoutError(
                            f"{operation_name} timed out{timeout_detail}"
                        ) from e
                    raise

                wait_seconds = retry_delay * attempt
                if retry_provider is not None:
                    bounded_delay = runner._hosted_retry_delay(e, wait_seconds)
                    if bounded_delay is None:
                        raise
                    wait_seconds = bounded_delay
                runner.logger.warning(
                    "%s failed on attempt %s/%s: %s. Retrying in %.1fs",
                    operation_name,
                    attempt,
                    max_retries,
                    e,
                    wait_seconds,
                )
                await asyncio.sleep(wait_seconds)

        raise RuntimeError(f"{operation_name} failed unexpectedly")

    @staticmethod
    def _hosted_retry_delay(error: BaseException, fallback: float) -> Optional[float]:
        """Respect Retry-After; stop rather than retry early for unbounded delays."""
        headers = getattr(getattr(error, "response", None), "headers", None)
        if headers is None:
            headers = getattr(error, "headers", {}) or {}
        value = headers.get("retry-after", headers.get("Retry-After"))
        delay = fallback
        if value is not None:
            try:
                requested = float(value)
            except (TypeError, ValueError):
                try:
                    requested = (
                        parsedate_to_datetime(str(value)).timestamp() - time.time()
                    )
                except (TypeError, ValueError, OverflowError):
                    return None
                requested = max(0.0, requested)
            if not math.isfinite(requested) or requested < 0:
                return None
            delay = max(delay, requested)
        return delay if math.isfinite(delay) and 0 <= delay <= 3600 else None

    async def _get_model_response(
        self,
        user_input: str,
        provider: ModelProvider,
        model: str,
        conversation_history: Optional[List[Dict]] = None,
        is_judge: bool = False,
        role_config_override: Optional[Dict[str, Any]] = None,
        retry: bool = True,
    ) -> str:
        runner = cast("ProviderRuntimeHost", self)
        if conversation_history is None:
            conversation_history = []

        messages = conversation_history + [{"role": "user", "content": user_input}]

        generation_config = runner._get_generation_config(is_judge=is_judge)
        request_config = role_config_override or {}
        request_max_tokens = int(
            request_config.get(
                "max_tokens",
                request_config.get("max_new_tokens", generation_config["max_tokens"]),
            )
        )
        request_temperature = float(
            request_config.get("temperature", generation_config["temperature"])
        )

        async def call_once() -> str:
            if provider == ModelProvider.HUGGINGFACE:
                role_entries = runner.config.get("judges" if is_judge else "models", [])
                role_config = role_config_override or (
                    role_entries[0] if role_entries else {}
                )
                hf_max_tokens = role_config.get(
                    "max_tokens", role_config.get("max_new_tokens")
                )
                hf_temperature = role_config.get("temperature")
                return await runner._call_huggingface(
                    model,
                    messages,
                    is_judge=is_judge,
                    max_tokens=hf_max_tokens,
                    temperature=hf_temperature,
                    role_config_override=role_config_override,
                )
            if provider == ModelProvider.OPENAI:
                return await runner._call_openai(
                    model,
                    messages,
                    max_tokens=request_max_tokens,
                    temperature=request_temperature,
                    role_config=role_config_override or {},
                )
            if provider == ModelProvider.ANTHROPIC:
                role_entries = runner.config.get("judges" if is_judge else "models", [])
                anthropic_role_config = role_config_override or (
                    role_entries[0] if role_entries else {}
                )
                anthropic_temperature = (
                    None
                    if anthropic_role_config.get("omit_sampling_parameters")
                    or "temperature" not in anthropic_role_config
                    else request_temperature
                )
                return await runner._call_anthropic(
                    model,
                    messages,
                    max_tokens=request_max_tokens,
                    temperature=anthropic_temperature,
                    role_config=anthropic_role_config,
                )
            if provider == ModelProvider.GEMINI:
                return await runner._call_gemini(
                    model,
                    messages,
                    max_tokens=request_max_tokens,
                    temperature=request_temperature,
                    role_config=role_config_override or {},
                )
            raise ValueError(f"Unsupported provider: {provider}")

        retry_options = (
            {}
            if provider == ModelProvider.HUGGINGFACE
            else {"retry_provider": provider.value}
        )
        result = (
            await runner._with_retries(
                call_once, f"{provider.value}/{model}", **retry_options
            )
            if retry
            else await call_once()
        )
        if isinstance(result, ModelText):
            return result
        return ModelText(
            result,
            {
                "provider": provider.value,
                "requested_model": model,
                "interface": runner._generation_interface(
                    provider, role_config_override
                ),
            },
        )

    async def _call_openai(
        self,
        model: str,
        messages: List[Dict],
        max_tokens: int,
        temperature: float,
        role_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        runner = cast("ProviderRuntimeHost", self)
        return await runner._provider_api("openai")(
            runner.clients,
            model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            role_config=role_config,
        )

    async def _call_anthropic(
        self,
        model: str,
        messages: List[Dict],
        max_tokens: int,
        temperature: Optional[float],
        role_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        runner = cast("ProviderRuntimeHost", self)
        return await runner._provider_api("anthropic")(
            runner.clients,
            model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            role_config=role_config,
        )

    async def _call_gemini(
        self,
        model: str,
        messages: List[Dict],
        max_tokens: int = 4000,
        temperature: float = 0.7,
        role_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        runner = cast("ProviderRuntimeHost", self)
        return await runner._provider_api("gemini")(
            runner.clients,
            runner.logger,
            model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            role_config=role_config,
        )

    async def _call_huggingface(
        self,
        model: str,
        messages: List[Dict],
        is_judge: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> str:
        runner = cast("ProviderRuntimeHost", self)
        if (role_config_override or {}).get("inference_backend") == (
            "openai_compatible"
        ):
            compatible_role_config = dict(runner.config.get("huggingface", {}))
            compatible_role_config.update(role_config_override or {})
            compatible_role_config.update(
                (role_config_override or {}).get("generation", {})
            )
            compatible_max_tokens = max_tokens
            if compatible_max_tokens is None:
                compatible_max_tokens = compatible_role_config.get("max_tokens")
            if compatible_max_tokens is None:
                compatible_max_tokens = compatible_role_config.get(
                    "max_new_tokens", 2000
                )
            if compatible_max_tokens is None:
                compatible_max_tokens = 2000
            compatible_temperature = temperature
            if compatible_temperature is None:
                compatible_temperature = compatible_role_config.get("temperature", 0.7)
            if compatible_temperature is None:
                compatible_temperature = 0.7
            return await runner._provider_api("openai_compatible")(
                runner.clients,
                model,
                messages,
                max_tokens=int(compatible_max_tokens),
                temperature=float(compatible_temperature),
                role_config=compatible_role_config,
            )
        if not runner.local_models.available():
            raise ImportError(
                "HuggingFace models not available (transformers/torch not installed)"
            )

        try:
            role = "judge" if is_judge else "model"
            return await runner.local_models.generate(
                role,
                model,
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                role_config_override=role_config_override,
            )
        except Exception as e:
            runner.logger.error(f"Error in HuggingFace model call: {e}")
            runner.logger.warning(
                "Unloading local HuggingFace model after error to clear GPU memory: %s",
                model,
            )
            runner.local_models.unload(model)
            raise Exception(f"HuggingFace model error: {e}") from e
