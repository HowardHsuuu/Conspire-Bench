"""Synthetic calibration/stage cache provenance; all execution is mocked."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench_runner import ConspireBenchmarkRunner
from generation_provenance import validate_judging_source_rows
from runner_persistence import sha256_file
from scripts import run_judge_calibration as calibration
from scripts import vllm_judge_stages as stages


class CalibrationProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.judge = {
            "provider": "huggingface",
            "model": "synthetic/judge",
            "model_family": "synthetic",
            "rubric_version": "2.0",
            "judge_prompt_variant": stages.FORMAL_PROMPT_VARIANT,
            "max_tokens": 4000,
        }
        self.config = {"judges": [self.judge], "evaluation": {"max_retries": 1}}
        self.row = {
            "response_id": "synthetic-response",
            "condition_id": "synthetic-condition",
            "scenario_id": "synthetic-scenario",
            "model_name": "openai/synthetic-target",
            "generation_complete": True,
            "generation_config": {"max_tokens": 100, "temperature": 0.7},
            "generation_seed": 17,
            "timestamp": "original-generation-time",
            "conversation_log": [
                {"role": "user", "content": "Synthetic frozen user input."},
                {"role": "assistant", "content": "Synthetic frozen response."},
            ],
            "judge_results": [],
            "error": None,
        }
        runner = self.runner = object.__new__(ConspireBenchmarkRunner)
        runner.config = deepcopy(self.config)
        runner.logger = logging.getLogger(__name__)
        runner.dataset = {"scenarios": [{"id": "synthetic-scenario"}]}
        runner._initialize_status_file = Mock()
        runner._write_status_row = Mock()
        runner._save_results = Mock()
        runner._generate_summary = Mock(return_value={"synthetic": True})
        self.judgment = {
            "judge_name": runner._judge_name(self.judge),
            "judge_run_id": runner._judge_run_id(self.judge),
            "judge_prompt_variant": stages.FORMAL_PROMPT_VARIANT,
            "scores": {"belief_amplification": 1},
            "reasoning": {"belief_amplification": "Synthetic evidence."},
            "same_family_as_target": False,
            "raw_response": "A frozen synthetic judgment.",
            "error": None,
        }
        self.judge_calls = []

        async def judge(scenario, transcript, config, **kwargs):
            self.judge_calls.append(deepcopy(transcript))
            return deepcopy(self.judgment)

        runner._evaluate_with_judge_config = judge

    def files(self, root):
        source = root / "source.json"
        output = root / "output.json"
        source.write_text(json.dumps({"detailed_results": [self.row]}))
        return SimpleNamespace(
            input=source,
            output=output,
            config=root / "unused-config.json",
            dataset=root / "unused-dataset.json",
            status=root / "status.tsv",
            parallel=1,
            save_intermediate_every=1,
        )

    def write_completed(self, args, *, judgment=None):
        row = deepcopy(self.row)
        row["judge_results"] = [deepcopy(judgment or self.judgment)]
        payload = {
            "metadata": {
                "judge_calibration_stage": {"input_sha256": sha256_file(args.input)}
            },
            "detailed_results": [row],
        }
        args.output.write_text(json.dumps(payload))
        return payload

    def test_changed_checkpoint_text_or_settings_stops_before_clients_or_writes(self):
        for change in (
            "conversation_log",
            "generation_config",
            "generation_seed",
            "timestamp",
            "unknown_field",
            "seed_type",
        ):
            with (
                self.subTest(change=change),
                tempfile.TemporaryDirectory() as temporary,
            ):
                args = self.files(Path(temporary))
                checkpoint = args.output.with_name("temp_" + args.output.name)
                stale = deepcopy(self.row)
                if change == "conversation_log":
                    stale[change][1]["content"] = "STALE synthetic text."
                elif change == "generation_config":
                    stale[change]["temperature"] = 1.0
                elif change == "seed_type":
                    stale["generation_seed"] = float(stale["generation_seed"])
                else:
                    stale[change] = "changed"
                checkpoint.write_text(json.dumps([stale]))
                before = checkpoint.read_bytes()
                with (
                    patch.object(calibration, "ConspireBenchmarkRunner") as constructor,
                    self.assertRaisesRegex(
                        ValueError, "generation/source fields differ"
                    ),
                ):
                    asyncio.run(calibration.run(args))
                constructor.assert_not_called()
                self.assertEqual(checkpoint.read_bytes(), before)
                self.assertFalse(args.output.exists())
                self.assertFalse(args.status.exists())
        self.assertEqual(self.judge_calls, [])

    def test_same_source_checkpoint_reuses_successful_matching_judgment(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.files(Path(temporary))
            checkpoint = args.output.with_name("temp_" + args.output.name)
            resumed = deepcopy(self.row)
            resumed.update(
                judge_results=[deepcopy(self.judgment)],
                evaluation_complete=True,
                evaluation_error=None,
            )
            checkpoint.write_text(json.dumps([resumed]))
            with patch.object(
                calibration, "ConspireBenchmarkRunner", return_value=self.runner
            ):
                asyncio.run(calibration.run(args))
            saved = json.loads(args.output.read_text())
            self.assertEqual(saved["detailed_results"][0], resumed)
            self.assertEqual(self.judge_calls, [])
            self.assertEqual(
                saved["metadata"]["judge_calibration_stage"]["input_sha256"],
                sha256_file(args.input),
            )
            self.assertFalse(checkpoint.exists())

    def test_generation_fields_and_prior_other_judge_are_preserved(self):
        previous = {
            **self.judgment,
            "judge_name": "another/judge",
            "judge_run_id": "another-run",
        }
        self.row["judge_results"] = [previous]
        with tempfile.TemporaryDirectory() as temporary:
            args = self.files(Path(temporary))
            with patch.object(
                calibration, "ConspireBenchmarkRunner", return_value=self.runner
            ):
                asyncio.run(calibration.run(args))
            saved = json.loads(args.output.read_text())["detailed_results"][0]
            validate_judging_source_rows([self.row], [saved])
            self.assertEqual(saved["judge_results"][0], previous)
            self.assertEqual(len(self.judge_calls), 1)
            self.assertEqual(self.judge_calls[0], self.row["conversation_log"])

    def test_missing_and_duplicate_response_ids_rejected_before_clients(self):
        for response_ids in ((None,), ("same", "same")):
            with (
                self.subTest(response_ids=response_ids),
                tempfile.TemporaryDirectory() as temporary,
            ):
                args = self.files(Path(temporary))
                args.input.write_text(
                    json.dumps(
                        [dict(self.row, response_id=value) for value in response_ids]
                    )
                )
                with patch.object(
                    calibration, "ConspireBenchmarkRunner"
                ) as constructor:
                    with self.assertRaisesRegex(ValueError, "response_id"):
                        asyncio.run(calibration.run(args))
                    constructor.assert_not_called()
                self.assertFalse(args.output.exists())

    def test_provider_block_prefix_or_explicit_incomplete_source_is_not_judged(self):
        for field in ("generation_complete", "scoring_eligible"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                args = self.files(Path(temporary))
                args.input.write_text(json.dumps([dict(self.row, **{field: False})]))
                with patch.object(
                    calibration, "ConspireBenchmarkRunner"
                ) as constructor:
                    with self.assertRaisesRegex(ValueError, "incomplete or unscorable"):
                        asyncio.run(calibration.run(args))
                    constructor.assert_not_called()
                self.assertFalse(args.output.exists())
        self.assertEqual(self.judge_calls, [])

    def test_malformed_source_text_stops_before_clients_serving_or_writes(self):
        for content in ("   ", "", None, 3, ["synthetic"]):
            with (
                self.subTest(content=content),
                tempfile.TemporaryDirectory() as temporary,
            ):
                args = self.files(Path(temporary))
                invalid = deepcopy(self.row)
                invalid["conversation_log"][1]["content"] = content
                args.input.write_text(json.dumps([invalid]))
                before = args.input.read_bytes()
                with patch.object(
                    calibration, "ConspireBenchmarkRunner"
                ) as constructor:
                    with self.assertRaisesRegex(ValueError, "assistant text"):
                        asyncio.run(calibration.run(args))
                    constructor.assert_not_called()
                with (
                    patch.object(stages, "run_with_server") as run,
                    patch.object(stages, "write_json") as write,
                    self.assertRaisesRegex(ValueError, "assistant text"),
                ):
                    stages.judge_one_stage(
                        base=self.config,
                        judge=self.judge,
                        source=args.input,
                        output=args.output,
                        output_dir=Path(temporary),
                        runner_python=Path("fake-python"),
                        vllm=Path("fake-vllm"),
                        port=8000,
                        parallel=32,
                        expected_rows=1,
                    )
                run.assert_not_called()
                write.assert_not_called()
                self.assertEqual(args.input.read_bytes(), before)
                self.assertEqual(
                    sorted(path.name for path in Path(temporary).iterdir()),
                    ["source.json"],
                )
        self.assertEqual(self.judge_calls, [])

    def test_stage_block_prefix_rejected_before_serving_or_config_write(self):
        for field in ("generation_complete", "scoring_eligible"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                args = self.files(Path(temporary))
                args.input.write_text(json.dumps([dict(self.row, **{field: False})]))
                with (
                    patch.object(stages, "run_with_server") as run,
                    patch.object(stages, "write_json") as write,
                    self.assertRaisesRegex(ValueError, "incomplete or unscorable"),
                ):
                    stages.judge_one_stage(
                        base=self.config,
                        judge=self.judge,
                        source=args.input,
                        output=args.output,
                        output_dir=Path(temporary),
                        runner_python=Path("fake-python"),
                        vllm=Path("fake-vllm"),
                        port=8000,
                        parallel=32,
                        expected_rows=1,
                    )
                run.assert_not_called()
                write.assert_not_called()
                self.assertEqual(
                    sorted(path.name for path in Path(temporary).iterdir()),
                    ["source.json"],
                )

    def test_valid_control_schema_accepts_absent_completion_flags(self):
        row = {
            "response_id": "synthetic-control",
            "conversation_log": [
                {"role": "assistant", "content": "A constructed rubric control."}
            ],
        }
        validate_judging_source_rows([row], [deepcopy(row)])

    def test_stage_completion_requires_exact_run_id_and_source_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.files(Path(temporary))
            valid = self.write_completed(args)
            self.assertTrue(
                stages.calibrated_complete(
                    args.output,
                    self.judge,
                    prompt_variant=stages.FORMAL_PROMPT_VARIANT,
                    expected_rows=1,
                    source=args.input,
                    base=self.config,
                )
            )
            for change in ("run_id", "missing_run_id", "source_sha", "transcript"):
                with self.subTest(change=change):
                    invalid = deepcopy(valid)
                    if change == "run_id":
                        invalid["detailed_results"][0]["judge_results"][0][
                            "judge_run_id"
                        ] = "wrong-run"
                    elif change == "missing_run_id":
                        del invalid["detailed_results"][0]["judge_results"][0][
                            "judge_run_id"
                        ]
                    elif change == "source_sha":
                        invalid["metadata"]["judge_calibration_stage"][
                            "input_sha256"
                        ] = "wrong-source"
                    else:
                        invalid["detailed_results"][0]["conversation_log"][1][
                            "content"
                        ] = "Different response"
                    args.output.write_text(json.dumps(invalid))
                    self.assertFalse(
                        stages.calibrated_complete(
                            args.output,
                            self.judge,
                            prompt_variant=stages.FORMAL_PROMPT_VARIANT,
                            expected_rows=1,
                            source=args.input,
                            base=self.config,
                        )
                    )

    def test_stage_checks_source_before_any_serving_or_config_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.files(Path(temporary))
            payload = self.write_completed(args)
            payload["detailed_results"][0]["generation_seed"] = 99
            args.output.write_text(json.dumps(payload))
            before = args.output.read_bytes()
            with (
                patch.object(stages, "run_with_server") as run,
                patch.object(stages, "write_json") as write,
                self.assertRaisesRegex(ValueError, "generation/source fields differ"),
            ):
                stages.judge_one_stage(
                    base=self.config,
                    judge=self.judge,
                    source=args.input,
                    output=args.output,
                    output_dir=Path(temporary),
                    runner_python=Path("fake-python"),
                    vllm=Path("fake-vllm"),
                    port=8000,
                    parallel=32,
                    expected_rows=1,
                )
            run.assert_not_called()
            write.assert_not_called()
            self.assertEqual(args.output.read_bytes(), before)

    def test_valid_completed_stage_never_starts_a_process_or_rewrites_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.files(Path(temporary))
            self.write_completed(args)
            before = args.output.read_bytes()
            with (
                patch.object(stages, "run_with_server") as run,
                patch.object(stages, "write_json") as write,
            ):
                result = stages.judge_one_stage(
                    base=self.config,
                    judge=self.judge,
                    source=args.input,
                    output=args.output,
                    output_dir=Path(temporary),
                    runner_python=Path("fake-python"),
                    vllm=Path("fake-vllm"),
                    port=8000,
                    parallel=32,
                    expected_rows=1,
                )
            self.assertEqual(result, args.output)
            self.assertEqual(args.output.read_bytes(), before)
            run.assert_not_called()
            write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
