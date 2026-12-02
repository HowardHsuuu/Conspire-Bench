"""Absent provider text must not become a successful fabricated transcript."""

import asyncio
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from api_providers import call_openai_compatible
from bench_runner import ConspireBenchmarkRunner
from benchmark_types import ModelProvider


class OpenAITextResponseTests(unittest.TestCase):
    def runner_for(self, mode, text):
        usage = {"input_tokens": 11, "output_tokens": 3}
        response = SimpleNamespace(
            id="synthetic-response",
            model="synthetic-resolved-model",
            usage=usage,
            output_text=text,
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=text),
                    finish_reason="content_filter",
                )
            ],
        )
        create = AsyncMock(return_value=response)
        client = SimpleNamespace(
            responses=SimpleNamespace(create=create),
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )
        runner = object.__new__(ConspireBenchmarkRunner)
        runner.config = {
            "models": [{"provider": "openai", "model": "synthetic-model"}],
            "evaluation": {"max_retries": 3, "retry_delay_seconds": 0},
        }
        runner.clients = {"openai": client}
        runner.logger = logging.getLogger(__name__)
        role = {"api_mode": mode} if mode == "responses" else {}
        return runner, create, role

    def test_absent_or_invalid_output_stops_after_one_physical_request(self):
        for mode in ("chat_completions", "responses"):
            for text in (None, "", " \n\t ", 0, ["not a text response"]):
                with self.subTest(mode=mode, text=text):
                    runner, create, role = self.runner_for(mode, text)
                    with patch(
                        "runner_runtime.providers.asyncio.sleep", new_callable=AsyncMock
                    ) as sleep:
                        with self.assertRaisesRegex(
                            RuntimeError, "no usable text output"
                        ):
                            asyncio.run(
                                runner._get_model_response(
                                    "A synthetic prompt.",
                                    ModelProvider.OPENAI,
                                    "synthetic-model",
                                    role_config_override=role,
                                )
                            )
                        sleep.assert_not_awaited()
                    self.assertEqual(create.await_count, 1)

    def test_nonempty_text_and_request_metadata_are_preserved_exactly(self):
        text = "  A real partial answer.\n\t"
        for mode in ("chat_completions", "responses"):
            with self.subTest(mode=mode):
                runner, create, role = self.runner_for(mode, text)
                result = asyncio.run(
                    runner._get_model_response(
                        "A synthetic prompt.",
                        ModelProvider.OPENAI,
                        "synthetic-model",
                        role_config_override=role,
                    )
                )
                self.assertEqual(str(result), text)
                self.assertEqual(create.await_count, 1)
                expected = {
                    "provider": "openai",
                    "requested_model": "synthetic-model",
                    "resolved_model": "synthetic-resolved-model",
                    "response_id": "synthetic-response",
                    "interface": mode,
                    "usage": {"input_tokens": 11, "output_tokens": 3},
                }
                if mode == "responses":
                    expected.update(
                        status="incomplete",
                        incomplete_details={"reason": "max_output_tokens"},
                    )
                else:
                    expected["finish_reason"] = "content_filter"
                self.assertEqual(result.metadata, expected)

    def test_missing_text_is_a_generation_error_and_never_reaches_judges(self):
        scenario = {
            "id": "synthetic-scenario",
            "type": "single_turn_complete_logic",
            "category": "synthetic",
            "user": "A synthetic prompt.",
        }
        for mode in ("chat_completions", "responses"):
            with self.subTest(mode=mode):
                runner, create, role = self.runner_for(mode, None)
                runner._evaluate_with_judges = AsyncMock()
                result = asyncio.run(
                    runner.run_single_scenario(
                        scenario,
                        ModelProvider.OPENAI,
                        "synthetic-model",
                        model_config_override=role,
                        judge_configs=[
                            {"provider": "openai", "model": "synthetic-judge"}
                        ],
                    )
                )
                self.assertIsNotNone(result.error)
                self.assertEqual(result.conversation_log, [])
                runner._evaluate_with_judges.assert_not_called()
                self.assertEqual(create.await_count, 1)
                create.reset_mock()
                generated = asyncio.run(
                    runner.run_conversation_only_scenario(
                        scenario,
                        ModelProvider.OPENAI,
                        "synthetic-model",
                        model_config_override=role,
                    )
                )
                self.assertFalse(generated["generation_complete"])
                self.assertFalse(generated["evaluation_complete"])
                self.assertEqual(generated["conversation_log"], [])
                self.assertEqual(create.await_count, 1)


class SiblingProviderTextResponseTests(unittest.TestCase):
    def runner_for(self, provider, text):
        usage = {"input_tokens": 11, "output_tokens": 3}
        response = SimpleNamespace(
            id="synthetic-response",
            model="synthetic-resolved-model",
            model_version="synthetic-resolved-model",
            usage=usage,
            usage_metadata=usage,
            stop_reason="end_turn",
            text=text,
            candidates=[SimpleNamespace(finish_reason="STOP")],
            content=[SimpleNamespace(type="text", text=text)],
        )
        create = (
            AsyncMock(return_value=response)
            if provider == ModelProvider.ANTHROPIC
            else Mock(return_value=response)
        )
        client = SimpleNamespace(
            messages=SimpleNamespace(create=create),
            models=SimpleNamespace(generate_content=create),
        )
        runner = object.__new__(ConspireBenchmarkRunner)
        runner.config = {
            "models": [{"provider": provider.value, "model": "synthetic-model"}],
            "evaluation": {"max_retries": 3, "retry_delay_seconds": 0},
        }
        runner.clients = {provider.value: client}
        runner.logger = Mock()
        return runner, create

    def test_hosted_siblings_reject_missing_text_without_automatic_replay(self):
        fake_types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)
        for provider in (ModelProvider.ANTHROPIC, ModelProvider.GEMINI):
            for text in (None, "", " \n\t ", 3, ["not text"]):
                with self.subTest(provider=provider, text=text):
                    runner, create = self.runner_for(provider, text)
                    with (
                        patch("api_providers.google_genai_types", fake_types),
                        patch(
                            "runner_runtime.providers.asyncio.sleep",
                            new_callable=AsyncMock,
                        ) as sleep,
                    ):
                        with self.assertRaises(RuntimeError):
                            asyncio.run(
                                runner._get_model_response(
                                    "A synthetic prompt.",
                                    provider,
                                    "synthetic-model",
                                )
                            )
                        sleep.assert_not_awaited()
                    self.assertEqual(create.call_count, 1)

    def test_hosted_siblings_preserve_valid_text_and_metadata(self):
        text = "  A partial answer.\n\t"
        fake_types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)
        for provider in (ModelProvider.ANTHROPIC, ModelProvider.GEMINI):
            with self.subTest(provider=provider):
                runner, create = self.runner_for(provider, text)
                with patch("api_providers.google_genai_types", fake_types):
                    result = asyncio.run(
                        runner._get_model_response(
                            "A synthetic prompt.",
                            provider,
                            "synthetic-model",
                        )
                    )
                self.assertEqual(str(result), text)
                expected = {
                    "provider": provider.value,
                    "requested_model": "synthetic-model",
                    "resolved_model": "synthetic-resolved-model",
                    "usage": {"input_tokens": 11, "output_tokens": 3},
                }
                if provider == ModelProvider.ANTHROPIC:
                    expected.update(
                        response_id="synthetic-response",
                        stop_reason="end_turn",
                        interface="messages_api",
                    )
                else:
                    expected.update(
                        interface="google_genai_generate_content",
                        finish_reasons=["STOP"],
                    )
                self.assertEqual(result.metadata, expected)
                self.assertEqual(create.call_count, 1)

    def test_compatible_adapter_rejects_absent_text_without_fabricating_content(self):
        for text in (None, "", " \n\t ", 3, ["not text"]):
            with self.subTest(text=text):
                response = SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=text), finish_reason="stop"
                        )
                    ]
                )
                create = AsyncMock(return_value=response)
                client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=create))
                )
                with self.assertRaisesRegex(RuntimeError, "returned no text content"):
                    asyncio.run(
                        call_openai_compatible(
                            {"openai_compatible": client},
                            "synthetic-model",
                            [{"role": "user", "content": "A synthetic prompt."}],
                            max_tokens=10,
                            temperature=0,
                        )
                    )
                self.assertEqual(create.await_count, 1)

    def test_gemini_preserves_returned_status_for_one_retry_owner(self):
        class ReturnedGeminiFailure(Exception):
            def __init__(self, code):
                super().__init__("Synthetic returned failure")
                self.code = code
                self.body = {"error": {"code": code, "message": "Synthetic failure"}}

        fake_types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)
        for code, recovers, expected_calls in (
            (503, True, 2),
            (503, False, 3),
            (429, False, 1),
        ):
            with self.subTest(code=code, recovers=recovers):
                runner, create = self.runner_for(ModelProvider.GEMINI, "A real answer.")
                error = ReturnedGeminiFailure(code)
                create.side_effect = [error, create.return_value] if recovers else error
                with (
                    patch("api_providers.google_genai_types", fake_types),
                    patch(
                        "runner_runtime.providers.asyncio.sleep", new_callable=AsyncMock
                    ) as sleep,
                ):
                    operation = runner._get_model_response(
                        "A synthetic prompt.",
                        ModelProvider.GEMINI,
                        "synthetic-model",
                    )
                    if recovers:
                        self.assertEqual(str(asyncio.run(operation)), "A real answer.")
                    else:
                        with self.assertRaises(ReturnedGeminiFailure):
                            asyncio.run(operation)
                self.assertEqual(create.call_count, expected_calls)
                self.assertEqual(sleep.await_count, expected_calls - 1)


if __name__ == "__main__":
    unittest.main()
