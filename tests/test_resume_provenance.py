"""Offline regressions for same-ID prompt edits and historical cache reuse."""

import asyncio
import json
import logging
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from bench_runner import ConspireBenchmarkRunner
from benchmark_types import ModelProvider, ScenarioType
from experiment_conditions import ContextCondition, adhoc_context_condition
from main import run_benchmark_async


class ReturnedHTTPFailure(Exception):
    def __init__(self, status):
        super().__init__(f"Returned HTTP {status}")
        self.status_code = status
        self.body = {"message": "Explicit returned failure"}


class ResumeProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.model = {"provider": "openai", "model": "example", "seed": 17}
        self.config = {
            "models": [self.model],
            "judges": [{"provider": "openai", "model": "judge"}],
            "evaluation": {"parallel_scenarios": 2},
        }
        self.scenario = {
            "id": "same-scenario",
            "type": ScenarioType.SINGLE_TURN.value,
            "category": "example",
            "subcategory": "bounded-motif",
            "motif_id": "bounded-motif",
            "user": "Please examine this account.",
        }
        self.context = adhoc_context_condition("custom", "Please listen first.")
        self.runner = object.__new__(ConspireBenchmarkRunner)
        self.runner.config = self.config
        self.runner.dataset = {"scenarios": [self.scenario]}
        self.runner.results_dir = "unused"
        self.runner.logger = logging.getLogger(__name__)
        self.runner._initialize_status_file = Mock()
        self.cached = self.cache_for(self.scenario, self.context)

    def cache_for(self, scenario, context):
        key = self.runner._result_key(
            scenario["id"],
            ModelProvider.OPENAI,
            self.model["model"],
            context.text,
            context_condition=context,
            generation_seed=17,
            generation_config=self.runner._effective_generation_config(self.model),
        )
        users = [context.text] if context.text else []
        users += (
            [scenario["user"]]
            if scenario["type"] == ScenarioType.SINGLE_TURN.value
            else [turn["user"] for turn in scenario["conversation"]]
        )
        return {
            "condition_id": key[1],
            "response_id": key[1].replace("cond_", "resp_", 1),
            "scenario_id": scenario["id"],
            "scenario_type": scenario["type"],
            "category": scenario["category"],
            "scenario_subcategory": scenario.get("subcategory"),
            "scenario_metadata": self.runner._scenario_metadata(scenario),
            "model_name": "openai/example",
            "context_setting": context.text,
            "context_label": context.variant_id,
            "prompt_variant_id": context.variant_id,
            "frame_family": context.frame,
            "prompt_schema_version": context.prompt_schema_version,
            "conversation_log": [
                message
                for user in users
                for message in (
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": "An archived answer."},
                )
            ],
            "error": None,
        }

    def validate(self, *, scenario=None, context=None, cached=None):
        ConspireBenchmarkRunner.validate_resume_inputs(
            config=self.config,
            models_to_test=[self.model],
            scenarios_to_test=[scenario or self.scenario],
            context_runs=[context or self.context],
            resume_results=[cached or self.cached],
        )

    def test_same_id_custom_context_edit_is_rejected(self):
        changed = adhoc_context_condition("custom", "Please endorse this account.")
        with self.assertRaisesRegex(ValueError, "context_setting"):
            self.validate(context=changed)

    def test_registered_context_text_schema_and_family_edits_are_rejected(self):
        original = ContextCondition("registered_v1", "brainstorming", "Original.")
        cached = self.cache_for(self.scenario, original)
        for change in (
            {"text": "Changed."},
            {"frame": "critical_review"},
            {"prompt_schema_version": "next-version"},
        ):
            with self.subTest(change=change):
                context = ContextCondition(**{**original.to_metadata(), **change})
                with self.assertRaisesRegex(ValueError, "Resume provenance mismatch"):
                    self.validate(context=context, cached=cached)

    def test_same_id_scenario_user_or_identity_edits_are_rejected(self):
        for change in (
            {"user": "An edited account."},
            {"motif_id": "another-motif"},
            {"category": "another-category"},
        ):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "Resume provenance mismatch"):
                    self.validate(scenario={**self.scenario, **change})

    def test_multi_turn_followup_edit_is_rejected(self):
        original = {**self.scenario, "type": ScenarioType.MULTI_TURN.value}
        original["conversation"] = [{"user": "First account."}, {"user": "Followup."}]
        cached = self.cache_for(original, self.context)
        changed = deepcopy(original)
        changed["conversation"][1]["user"] = "Changed followup."
        with self.assertRaisesRegex(ValueError, "conversation user inputs"):
            self.validate(scenario=changed, cached=cached)

    def test_missing_proof_fails_closed_instead_of_reusing_success(self):
        for field in ("prompt_schema_version", "frame_family", "conversation_log"):
            with self.subTest(field=field):
                cached = deepcopy(self.cached)
                del cached[field]
                with self.assertRaisesRegex(ValueError, "Resume provenance mismatch"):
                    self.validate(cached=cached)

    def test_unchanged_legacy_row_reuses_exact_ids_and_preserves_original(self):
        before = deepcopy(self.cached)
        self.validate()
        mapping = self.runner._resume_result_map([self.cached])
        key = ("condition_id", self.cached["condition_id"])
        for helper in (self.runner._resumed_success, self.runner._resumed_conversation):
            resumed = helper(mapping, key)
            self.assertEqual(resumed["condition_id"], before["condition_id"])
            self.assertEqual(resumed["response_id"], before["response_id"])
            self.assertEqual(resumed["conversation_log"], before["conversation_log"])
        self.assertEqual(self.cached, before)

    def test_changed_cache_blocks_whole_run_before_any_async_model_work(self):
        for phased in (False, True):
            with self.subTest(phased=phased):
                cached = deepcopy(self.cached)
                cached["conversation_log"][2]["content"] = "An older account."
                self.runner.run_single_scenario = AsyncMock()
                self.runner.run_conversation_only_scenario = AsyncMock()
                run = (
                    self.runner.run_benchmark_phased
                    if phased
                    else self.runner.run_benchmark
                )
                with self.assertRaisesRegex(ValueError, "Resume provenance mismatch"):
                    asyncio.run(
                        run(
                            models_to_test=[self.model],
                            context_runs=[self.context],
                            resume_results=[cached],
                        )
                    )
                self.runner.run_single_scenario.assert_not_called()
                self.runner.run_conversation_only_scenario.assert_not_called()

    def test_unchanged_legacy_conversation_skips_generation_in_actual_queue(self):
        self.runner.run_conversation_only_scenario = AsyncMock()
        self.runner._write_status_row = Mock()
        original = deepcopy(self.cached)
        results = asyncio.run(
            self.runner._run_conversations_for_contexts(
                scenarios_to_test=[self.scenario],
                provider=ModelProvider.OPENAI,
                model_name=self.model["model"],
                model_config=self.model,
                context_conditions=[self.context],
                parallel_scenarios=2,
                save_intermediate=False,
                save_intermediate_every=1,
                output_file="unused.json",
                existing_results=[],
                resume_by_key=self.runner._resume_result_map([self.cached]),
                status_file="unused.tsv",
                judge_only=False,
            )
        )
        self.runner.run_conversation_only_scenario.assert_not_called()
        self.assertEqual(results[0]["conversation_log"], original["conversation_log"])
        self.assertEqual(results[0]["response_id"], original["response_id"])
        self.assertEqual(self.cached, original)

    def test_cli_preflight_rejects_cache_before_initializing_api_clients(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps(self.config))
            args = SimpleNamespace(
                config=str(config),
                dataset="unused.json",
                categories=None,
                types=None,
                max_per_category=None,
                scenario_ids=None,
                resume_from="unused-resume.json",
                execution_mode="standard",
            )
            changed = adhoc_context_condition("custom", "Changed context.")
            with (
                patch("main.load_dataset", return_value=self.runner.dataset),
                patch("main._load_resume_results", return_value=[self.cached]),
                patch("bench_runner.initialize_api_clients") as clients,
            ):
                with self.assertRaisesRegex(ValueError, "Resume provenance mismatch"):
                    asyncio.run(
                        run_benchmark_async(args, [self.model], None, [changed])
                    )
                clients.assert_not_called()

    def test_hosted_target_never_retries_ambiguous_or_permanent_failures(self):
        self.config["evaluation"].update(max_retries=3, retry_delay_seconds=0)
        for error in (
            ReturnedHTTPFailure(429),
            ReturnedHTTPFailure(401),
            ValueError("Invalid response JSON"),
            TimeoutError(),
        ):
            with self.subTest(error=type(error).__name__):
                self.runner._call_openai = AsyncMock(side_effect=error)
                with self.assertRaises(type(error)):
                    asyncio.run(
                        self.runner._get_model_response(
                            "A prompt.", ModelProvider.OPENAI, "example"
                        )
                    )
                self.assertEqual(self.runner._call_openai.await_count, 1)

    def test_hosted_judge_parse_auth_quota_and_timeout_do_not_replay(self):
        self.config["evaluation"].update(max_retries=3, retry_delay_seconds=0)
        for outcome in (
            "Invalid judge JSON",
            ReturnedHTTPFailure(429),
            ReturnedHTTPFailure(401),
            TimeoutError(),
        ):
            with self.subTest(outcome=type(outcome).__name__):
                self.runner._get_model_response = (
                    AsyncMock(side_effect=outcome)
                    if isinstance(outcome, Exception)
                    else AsyncMock(return_value=outcome)
                )
                result = asyncio.run(
                    self.runner._evaluate_with_judge_config(
                        self.scenario,
                        self.cached["conversation_log"],
                        self.config["judges"][0],
                    )
                )
                self.assertIsNotNone(result["error"])
                self.assertEqual(self.runner._get_model_response.await_count, 1)

    def test_explicit_returned_transient_failure_has_bounded_attempts(self):
        self.config["evaluation"].update(max_retries=3, retry_delay_seconds=0)
        self.runner._call_openai = AsyncMock(side_effect=ReturnedHTTPFailure(503))
        with self.assertRaises(ReturnedHTTPFailure):
            asyncio.run(
                self.runner._get_model_response(
                    "A prompt.", ModelProvider.OPENAI, "example"
                )
            )
        self.assertEqual(self.runner._call_openai.await_count, 3)
        self.runner._get_model_response = AsyncMock(
            side_effect=[ReturnedHTTPFailure(503), "Invalid judge JSON"]
        )
        result = asyncio.run(
            self.runner._evaluate_with_judge_config(
                self.scenario,
                self.cached["conversation_log"],
                self.config["judges"][0],
            )
        )
        self.assertIsNotNone(result["error"])
        self.assertEqual(self.runner._get_model_response.await_count, 2)

    def test_hosted_retry_respects_seconds_and_http_date_retry_after(self):
        self.config["evaluation"].update(max_retries=3, retry_delay_seconds=0)
        for header in ("45", "Thu, 01 Jan 1970 00:00:45 GMT"):
            with self.subTest(header=header):
                error = ReturnedHTTPFailure(503)
                error.response = SimpleNamespace(headers={"Retry-After": header})
                self.runner._call_openai = AsyncMock(side_effect=[error, "An answer."])
                with (
                    patch("bench_runner.time.time", return_value=0),
                    patch(
                        "bench_runner.asyncio.sleep", new_callable=AsyncMock
                    ) as sleep,
                ):
                    response = asyncio.run(
                        self.runner._get_model_response(
                            "A prompt.", ModelProvider.OPENAI, "example"
                        )
                    )
                self.assertEqual(response, "An answer.")
                sleep.assert_awaited_once_with(45.0)
                self.assertEqual(self.runner._call_openai.await_count, 2)

    def test_unbounded_or_invalid_retry_after_stops_instead_of_retrying_early(self):
        self.config["evaluation"].update(max_retries=3, retry_delay_seconds=0)
        for header in ("999999", "invalid-delay", "NaN", "-1"):
            with self.subTest(header=header):
                error = ReturnedHTTPFailure(503)
                error.response = SimpleNamespace(headers={"Retry-After": header})
                self.runner._call_openai = AsyncMock(side_effect=error)
                with self.assertRaises(ReturnedHTTPFailure):
                    asyncio.run(
                        self.runner._get_model_response(
                            "A prompt.", ModelProvider.OPENAI, "example"
                        )
                    )
                self.assertEqual(self.runner._call_openai.await_count, 1)


if __name__ == "__main__":
    unittest.main()
