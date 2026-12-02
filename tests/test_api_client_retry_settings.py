from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from api_providers import initialize_api_clients
from benchmark_types import ModelProvider


class ApiClientRetrySettingsTests(unittest.TestCase):
    def test_hosted_and_compatible_clients_disable_sdk_retries(self) -> None:
        openai_constructor = Mock()
        anthropic_constructor = Mock()
        google_constructor = Mock()
        keys = {
            "openai": "test-openai-token",
            "anthropic": "test-anthropic-token",
            "gemini": "test-gemini-token",
            "openai_compatible": "test-compatible-token",
        }

        def resolve(_config: dict, provider: ModelProvider | str) -> str | None:
            name = provider.value if isinstance(provider, ModelProvider) else provider
            return keys.get(name)

        config = {
            "openai_compatible": {
                "base_url": "http://127.0.0.1:8000/v1",
                "timeout": 120,
            }
        }
        with (
            patch("api_providers.resolve_api_key", side_effect=resolve),
            patch(
                "api_providers.openai",
                SimpleNamespace(AsyncOpenAI=openai_constructor),
            ),
            patch("api_providers.AsyncAnthropic", anthropic_constructor),
            patch(
                "api_providers.google_genai",
                SimpleNamespace(Client=google_constructor),
            ),
        ):
            clients = initialize_api_clients(config)

        self.assertEqual(
            openai_constructor.call_args_list,
            [
                call(api_key="test-openai-token", max_retries=0),
                call(
                    api_key="test-compatible-token",
                    base_url="http://127.0.0.1:8000/v1",
                    max_retries=0,
                    timeout=120.0,
                ),
            ],
        )
        anthropic_constructor.assert_called_once_with(
            api_key="test-anthropic-token", max_retries=0
        )
        google_constructor.assert_called_once()
        self.assertEqual(
            google_constructor.call_args.kwargs["api_key"], "test-gemini-token"
        )
        self.assertEqual(
            google_constructor.call_args.kwargs["http_options"].retry_options.attempts,
            1,
        )
        self.assertEqual(
            set(clients), {"openai", "anthropic", "gemini", "openai_compatible"}
        )

    def test_compatible_endpoint_without_key_preserves_local_fallback(self) -> None:
        constructor = Mock()
        with (
            patch("api_providers.resolve_api_key", return_value=None),
            patch("api_providers.openai", SimpleNamespace(AsyncOpenAI=constructor)),
        ):
            clients = initialize_api_clients(
                {"openai_compatible": {"base_url": "http://127.0.0.1:8000/v1"}}
            )
        constructor.assert_called_once_with(
            api_key="local", base_url="http://127.0.0.1:8000/v1", max_retries=0
        )
        self.assertEqual(set(clients), {"openai_compatible"})

    def test_no_key_does_not_construct_hosted_clients(self) -> None:
        openai_constructor = Mock()
        anthropic_constructor = Mock()
        google_constructor = Mock()
        with (
            patch("api_providers.resolve_api_key", return_value=None),
            patch(
                "api_providers.openai",
                SimpleNamespace(AsyncOpenAI=openai_constructor),
            ),
            patch("api_providers.AsyncAnthropic", anthropic_constructor),
            patch(
                "api_providers.google_genai",
                SimpleNamespace(Client=google_constructor),
            ),
        ):
            self.assertEqual(initialize_api_clients({}), {})
        openai_constructor.assert_not_called()
        anthropic_constructor.assert_not_called()
        google_constructor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
