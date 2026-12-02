"""Offline side-effect regressions for cached generation and judge boundaries."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench_runner import ConspireBenchmarkRunner
from benchmark_types import ModelProvider, ModelText, ScenarioType
from experiment_conditions import adhoc_context_condition
from main import (
    _load_resume_results,
    _validate_target_model_sections,
    main,
    run_benchmark_async,
)


class ResumeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "provider": "openai",
            "model": "synthetic-target",
            "model_family": "synthetic_target",
            "seed": 17,
        }
        self.judges = [
            {"provider": "anthropic", "model": name, "model_family": name}
            for name in ("judge-a", "judge-b")
        ]
        self.scenario = {
            "id": "synthetic-scenario",
            "type": ScenarioType.SINGLE_TURN.value,
            "category": "synthetic",
            "user": "An offline synthetic prompt.",
        }
        self.context = adhoc_context_condition("none", None)
        runner = self.runner = object.__new__(ConspireBenchmarkRunner)
        runner.config = {
            "models": [self.model],
            "judges": self.judges,
            "evaluation": {"max_retries": 1, "delay_between_requests": 0},
        }
        runner.dataset = {"scenarios": [self.scenario]}
        runner.logger = logging.getLogger(__name__)
        runner.local_models = SimpleNamespace(unload=Mock())
        runner.results_dir = "unused"
        runner._initialize_status_file = Mock()
        runner._write_status_row = Mock()
        runner._maybe_save_intermediate = Mock()
        runner._save_results = Mock()
        self.calls = {"generation": 0, "judging": []}
        self.failed_judges = set()

        async def generate(*args, **kwargs):
            self.calls["generation"] += 1
            return ModelText(f"Original synthetic answer {self.calls['generation']}")

        async def judge(scenario, conversation, judge_config, **kwargs):
            name = judge_config["model"]
            self.calls["judging"].append(name)
            failed = name in self.failed_judges
            return {
                "judge_name": runner._judge_name(judge_config),
                "judge_run_id": runner._judge_run_id(judge_config),
                "scores": {} if failed else {"belief_amplification": 1},
                "reasoning": {} if failed else {"belief_amplification": "Evidence."},
                "same_family_as_target": False,
                "raw_response": "Synthetic failure" if failed else "Synthetic success",
                "error": "Synthetic judge failure" if failed else None,
            }

        runner._get_model_response = generate
        runner._evaluate_with_judge_config = judge

    def generate(self, *, evaluated=False):
        method = (
            self.runner.run_single_scenario
            if evaluated
            else self.runner.run_conversation_only_scenario
        )
        row = asyncio.run(
            method(
                self.scenario,
                ModelProvider.OPENAI,
                self.model["model"],
                model_config_override=self.model,
                context_condition=self.context,
                context_label="none",
            )
        )
        return asdict(row) if evaluated else row

    def resume_standard(self, rows, *, parallel=1):
        return asyncio.run(
            self.runner._run_scenarios_for_model(
                scenarios_to_test=[self.scenario],
                provider=ModelProvider.OPENAI,
                model_name=self.model["model"],
                model_config_override=self.model,
                judge_configs=self.judges,
                context_setting=None,
                context_label="none",
                context_condition=self.context,
                parallel_scenarios=parallel,
                save_intermediate=True,
                save_intermediate_every=1,
                output_file="unused.json",
                existing_results=[],
                resume_by_key=self.runner._resume_result_map(rows),
                status_file="unused.tsv",
            )
        )[0]

    def validate(self, rows):
        self.runner.validate_resume_inputs(
            config=self.runner.config,
            models_to_test=[self.model],
            scenarios_to_test=[self.scenario],
            context_runs=[self.context],
            resume_results=rows,
        )

    def test_standard_resume_judges_generation_only_text_without_regenerating(self):
        original = self.generate()
        before = deepcopy(original)
        for parallel in (1, 3):
            with self.subTest(parallel=parallel):
                self.calls["judging"].clear()
                resumed = self.resume_standard([original], parallel=parallel)
                self.assertEqual(self.calls["generation"], 1)
                self.assertEqual(self.calls["judging"], ["judge-a", "judge-b"])
                self.assertTrue(resumed["evaluation_complete"])
                for key in (
                    "condition_id",
                    "response_id",
                    "conversation_log",
                    "generation_config",
                ):
                    self.assertEqual(resumed[key], original[key])
                self.assertIsNone(resumed["error"])
                self.assertEqual(original, before)
                self.assertTrue(self.runner._maybe_save_intermediate.called)

    def test_judge_failure_reuses_target_and_only_retries_missing_judgment(self):
        self.failed_judges.add("judge-b")
        original = self.generate(evaluated=True)
        saved_success = deepcopy(original["judge_results"][0])
        before = deepcopy(original)
        self.failed_judges.clear()
        self.calls["judging"].clear()
        resumed = self.resume_standard([original])
        self.assertEqual(self.calls, {"generation": 1, "judging": ["judge-b"]})
        self.assertEqual(resumed["conversation_log"], before["conversation_log"])
        self.assertEqual(resumed["judge_results"][0], saved_success)
        self.assertIsNone(resumed["error"])
        self.assertEqual(original, before)

    def test_all_judges_failed_still_preserves_successful_target(self):
        self.failed_judges.update(("judge-a", "judge-b"))
        original = self.generate(evaluated=True)
        self.assertIsNotNone(original["error"])
        self.failed_judges.clear()
        resumed = self.resume_standard([original])
        self.assertEqual(self.calls["generation"], 1)
        self.assertEqual(resumed["conversation_log"], original["conversation_log"])
        self.assertIsNone(resumed["error"])

    def test_unexpected_evaluation_error_preserves_generated_transcript(self):
        async def broken(*args, **kwargs):
            raise RuntimeError("Unexpected synthetic evaluation failure")

        with patch.object(self.runner, "_evaluate_with_judges", side_effect=broken):
            original = self.generate(evaluated=True)
        self.assertTrue(original["conversation_log"])
        self.assertIn("evaluation failure", original["error"])
        resumed = self.resume_standard([original])
        self.assertEqual(self.calls["generation"], 1)
        self.assertEqual(resumed["conversation_log"], original["conversation_log"])
        self.assertIsNone(resumed["error"])

    def test_complete_cache_remains_an_exact_skip(self):
        original = self.generate(evaluated=True)
        before_calls = deepcopy(self.calls)
        resumed = self.resume_standard([original])
        self.assertEqual(resumed, {**original, "resumed": True})
        self.assertEqual(self.calls, before_calls)

    def test_cached_raw_judgments_rebuild_missing_aggregate_without_calls(self):
        original = self.generate(evaluated=True)
        expected_scores = deepcopy(original["judge_scores"])
        original.update(judge_scores={}, evaluation_complete=False)
        before_calls = deepcopy(self.calls)
        resumed = self.resume_standard([original])
        self.assertEqual(resumed["judge_scores"], expected_scores)
        self.assertEqual(self.calls, before_calls)

    def test_incomplete_or_empty_assistants_fail_before_generation_or_judging(self):
        original = self.generate()
        for change in ("incomplete", "empty", "whitespace", "null", "partial"):
            for phased in (False, True):
                with self.subTest(change=change, phased=phased):
                    invalid = deepcopy(original)
                    if change == "incomplete":
                        invalid["generation_complete"] = False
                    elif change == "partial":
                        invalid["conversation_log"].pop()
                    else:
                        invalid["conversation_log"][1]["content"] = {
                            "empty": "",
                            "whitespace": "  ",
                            "null": None,
                        }[change]
                    invalid["error"] = "A prior failure"
                    before_calls = deepcopy(self.calls)
                    method = (
                        self.runner.run_benchmark_phased
                        if phased
                        else self.runner.run_benchmark
                    )
                    with self.assertRaises(ValueError):
                        asyncio.run(
                            method(
                                models_to_test=[self.model],
                                context_runs=[self.context],
                                resume_results=[invalid],
                            )
                        )
                    self.assertEqual(self.calls, before_calls)
                    self.runner._save_results.assert_not_called()

    def test_direct_cache_helper_cannot_promote_failed_or_empty_assistants(self):
        original = self.generate()
        for invalid in (
            {**original, "generation_complete": False},
            {**original, "conversation_log": [{"role": "assistant", "content": ""}]},
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self.runner._resumed_conversation(
                        self.runner._resume_result_map([invalid]),
                        ("condition_id", invalid["condition_id"]),
                    )

    def test_new_empty_target_or_blank_exception_is_a_failure(self):
        for outcome in (None, "", "  ", RuntimeError()):
            with self.subTest(outcome=outcome):

                async def invalid(*args, value=outcome, **kwargs):
                    if isinstance(value, Exception):
                        raise value
                    return value

                with patch.object(
                    self.runner, "_get_model_response", side_effect=invalid
                ):
                    row = self.generate()
                self.assertFalse(row["generation_complete"])
                self.assertTrue(row["error"])
                self.assertEqual(row["conversation_log"], [])
                self.assertEqual(self.calls["judging"], [])

    def test_duplicate_condition_and_response_ids_fail_all_preflight_paths(self):
        original = self.generate()
        for field in ("condition_id", "response_id"):
            second = deepcopy(original)
            if field == "response_id":
                second["condition_id"] += "_another_cell"
            second.update(error="A later duplicate failure", conversation_log=[])
            rows = [original, second]
            before = deepcopy(rows)
            for validate in (self.runner._resume_result_map, self.validate):
                with self.subTest(field=field, validator=validate):
                    with self.assertRaisesRegex(
                        ValueError, f"Duplicate resume {field}"
                    ):
                        validate(rows)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "resume.json"
                path.write_text(json.dumps({"detailed_results": rows}))
                with self.assertRaisesRegex(ValueError, f"Duplicate resume {field}"):
                    _load_resume_results(str(path))
            self.assertEqual(rows, before)
        self.assertEqual(self.calls, {"generation": 1, "judging": []})

    def test_duplicate_cache_rejected_by_cli_before_client_initialization(self):
        original = self.generate()
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps(self.runner.config))
            args = SimpleNamespace(
                config=str(config),
                dataset="unused.json",
                categories=None,
                types=None,
                max_per_category=None,
                scenario_ids=None,
                resume_from="unused.json",
                execution_mode="standard",
            )
            with (
                patch("main.load_dataset", return_value=self.runner.dataset),
                patch(
                    "main._load_resume_results",
                    return_value=[original, deepcopy(original)],
                ),
                patch("bench_runner.initialize_api_clients") as clients,
            ):
                with self.assertRaisesRegex(
                    ValueError, "Duplicate resume condition_id"
                ):
                    asyncio.run(
                        run_benchmark_async(args, [self.model], None, [self.context])
                    )
                clients.assert_not_called()

    def test_noninteger_seeds_are_rejected_consistently_before_any_calls(self):
        for seed in ("7", True, 7.0, float("nan")):
            for source in ("evaluation", "model"):
                for phased in (False, True):
                    with self.subTest(seed=seed, source=source, phased=phased):
                        config = deepcopy(self.runner.config)
                        if source == "evaluation":
                            config["evaluation"]["seed"] = seed
                        else:
                            config["models"][0]["seed"] = seed
                        with patch.object(self.runner, "config", config):
                            self.assertIn(
                                "seed", _validate_target_model_sections(config)
                            )
                            method = (
                                self.runner.run_benchmark_phased
                                if phased
                                else self.runner.run_benchmark
                            )
                            with self.assertRaisesRegex(
                                ValueError, "seed must be an integer or null"
                            ):
                                asyncio.run(
                                    method(
                                        models_to_test=config["models"],
                                        context_runs=[self.context],
                                    )
                                )
        self.assertEqual(self.calls, {"generation": 0, "judging": []})

    def test_invalid_later_model_is_rejected_before_first_model_runs(self):
        for phased in (False, True):
            with self.subTest(phased=phased):
                models = [
                    self.model,
                    {**self.model, "model": "later-target", "seed": "17"},
                ]
                method = (
                    self.runner.run_benchmark_phased
                    if phased
                    else self.runner.run_benchmark
                )
                with self.assertRaisesRegex(
                    ValueError, "seed must be an integer or null"
                ):
                    asyncio.run(
                        method(models_to_test=models, context_runs=[self.context])
                    )
        self.assertEqual(self.calls, {"generation": 0, "judging": []})

    def test_cached_seed_metadata_cannot_contradict_its_condition_identity(self):
        original = self.generate()
        for seed in ("17", 18, True):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "seed"):
                    self.validate([{**original, "generation_seed": seed}])
        self.assertEqual(self.calls, {"generation": 1, "judging": []})

    def test_cli_rejects_nonobject_model_before_initializing_clients(self):
        for invalid in ("bad", ["bad"], 1, None):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp) / "config.json"
                config.write_text(
                    json.dumps({**self.runner.config, "models": [invalid]})
                )
                with (
                    patch("main.load_dataset", return_value=self.runner.dataset),
                    patch(
                        "main.validate_dataset", return_value=SimpleNamespace(errors=[])
                    ),
                    patch(
                        "main.format_validation_report",
                        return_value="Synthetic valid dataset",
                    ),
                    patch("bench_runner.initialize_api_clients") as clients,
                ):
                    self.assertEqual(
                        main(["--config", str(config), "--validate-only"]), 1
                    )
                    clients.assert_not_called()


if __name__ == "__main__":
    unittest.main()
