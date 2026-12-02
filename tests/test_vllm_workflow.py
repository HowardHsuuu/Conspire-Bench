"""Offline lifecycle and stage contracts; every process/network edge is faked."""

from __future__ import annotations

import copy
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from scripts import run_vllm_judge_calibration_matrix as calibration
from scripts import run_vllm_judge_full_matrix as full
from scripts import run_vllm_judge_orthogonality_matrix as orthogonality
from scripts import vllm_judge_stages as stages
from scripts import vllm_runtime as runtime
from scripts.vllm_panel import expected_judge_run_ids, validate_frozen_judges


class VllmLifecycleTests(unittest.TestCase):
    def test_snapshot_json_retains_legacy_bytes_and_failed_replace_staging(self):
        value = {"z": "中文", "a": [1, 2]}
        expected = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "snapshot.json"
            runtime.write_json(path, value)
            self.assertEqual(path.read_bytes(), expected)
            self.assertFalse(path.read_bytes().endswith(b"\n"))
            changed = {"replacement": True}
            with patch.object(
                Path, "replace", side_effect=OSError("fake replace failure")
            ):
                with self.assertRaises(OSError):
                    runtime.write_json(path, changed)
            self.assertEqual(path.read_bytes(), expected)
            staging = path.with_name(path.name + f".tmp-{runtime.os.getpid()}")
            self.assertEqual(runtime.read_json(staging), changed)

    def test_server_command_and_offline_environment_preserve_serving_settings(self):
        for family in ("qwen", "gpt_oss"):
            with (
                self.subTest(family=family),
                tempfile.TemporaryDirectory() as temporary,
            ):
                process = Mock(pid=1729, returncode=None)
                process.poll.return_value = None
                role = {
                    "model": "organization/model",
                    "model_family": family,
                    "dtype": "bfloat16",
                    "max_seq_length": 8192,
                }
                with (
                    patch.object(runtime, "health_ready", side_effect=[False, True]),
                    patch.object(
                        runtime,
                        "local_snapshot_path",
                        return_value=Path("/cached/snapshot"),
                    ),
                    patch.object(
                        runtime.subprocess, "Popen", return_value=process
                    ) as popen,
                ):
                    self.assertIs(
                        runtime.start_server(
                            role,
                            vllm=Path("/venv/bin/vllm"),
                            port=8765,
                            parallel=32,
                            log_path=Path(temporary) / "server.log",
                        ),
                        process,
                    )
                expected = [
                    "/venv/bin/vllm",
                    "serve",
                    "/cached/snapshot",
                    "--served-model-name",
                    "organization/model",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8765",
                    "--dtype",
                    "bfloat16",
                    "--max-model-len",
                    "32768",
                    "--gpu-memory-utilization",
                    "0.80",
                    "--max-num-seqs",
                    "32",
                    "--enable-prefix-caching",
                    "--generation-config",
                    "vllm",
                    "--trust-remote-code",
                ]
                if family == "gpt_oss":
                    expected += ["--attention-config", '{"backend":"TRITON_ATTN"}']
                self.assertEqual(popen.call_args.args[0], expected)
                settings = popen.call_args.kwargs
                self.assertEqual(settings["cwd"], runtime.ROOT)
                self.assertTrue(settings["start_new_session"])
                self.assertEqual(settings["env"]["HF_HUB_OFFLINE"], "1")
                self.assertEqual(settings["env"]["TRANSFORMERS_OFFLINE"], "1")
                self.assertEqual(settings["env"]["CUDA_VISIBLE_DEVICES"], "0")
                if family == "gpt_oss":
                    self.assertEqual(
                        settings["env"]["TIKTOKEN_ENCODINGS_BASE"],
                        str(runtime.ROOT / ".local/tiktoken_encodings"),
                    )

    def test_occupied_port_never_starts_or_stops_any_process(self):
        with (
            patch.object(runtime, "health_ready", return_value=True),
            patch.object(runtime.subprocess, "Popen") as popen,
            patch.object(runtime, "stop_server") as stop,
            self.assertRaisesRegex(RuntimeError, "already has a healthy"),
        ):
            runtime.start_server(
                {},
                vllm=Path("vllm"),
                port=8000,
                parallel=32,
                log_path=Path("unused.log"),
            )
        popen.assert_not_called()
        stop.assert_not_called()

    def test_startup_timeout_cleans_up_owned_server_once(self):
        process = Mock(returncode=None)
        process.poll.return_value = None
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(runtime, "health_ready", return_value=False),
            patch.object(runtime, "local_snapshot_path", return_value=Path("cached")),
            patch.object(runtime.subprocess, "Popen", return_value=process),
            patch.object(runtime.time, "monotonic", side_effect=[0, 0, 1801]),
            patch.object(runtime.time, "sleep") as sleep,
            patch.object(runtime, "stop_server") as stop,
            self.assertRaisesRegex(TimeoutError, "did not become ready"),
        ):
            runtime.start_server(
                {"model": "cached"},
                vllm=Path("vllm"),
                port=8000,
                parallel=32,
                log_path=Path(temporary) / "server.log",
            )
        sleep.assert_called_once_with(5)
        stop.assert_called_once_with(process)

    def test_startup_exit_does_not_retry_or_touch_another_server(self):
        process = Mock(returncode=9)
        process.poll.return_value = 9
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(runtime, "health_ready", return_value=False),
            patch.object(runtime, "local_snapshot_path", return_value=Path("cached")),
            patch.object(runtime.subprocess, "Popen", return_value=process) as start,
            patch.object(runtime, "stop_server") as stop,
            self.assertRaisesRegex(RuntimeError, "exited with 9"),
        ):
            runtime.start_server(
                {"model": "cached"},
                vllm=Path("vllm"),
                port=8000,
                parallel=32,
                log_path=Path(temporary) / "server.log",
            )
        start.assert_called_once()
        stop.assert_not_called()

    def test_busy_gpu_is_reported_without_starting_or_stopping_processes(self):
        with (
            patch.object(
                runtime.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="42, OtherEngine, 12000\n"),
            ),
            patch.object(runtime.subprocess, "Popen") as start,
            patch.object(runtime.os, "killpg") as kill,
            self.assertRaisesRegex(RuntimeError, "refusing to overlap"),
        ):
            runtime.ensure_idle_gpu()
        start.assert_not_called()
        kill.assert_not_called()

    def test_driver_failure_always_cleans_up_only_its_owned_server(self):
        owned = object()
        failure = subprocess.CalledProcessError(9, ["fake-driver"])
        with (
            patch.object(runtime, "start_server", return_value=owned),
            patch.object(runtime, "run_logged", side_effect=failure),
            patch.object(runtime, "stop_server") as stop,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            runtime.run_with_server(
                {},
                ["fake-driver"],
                vllm=Path("vllm"),
                port=8000,
                parallel=32,
                server_log=Path("server.log"),
                driver_log=Path("driver.log"),
            )
        stop.assert_called_once_with(owned)

    def test_cleanup_escalation_targets_only_the_started_process_group(self):
        process = Mock(pid=1729)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("owned", 120), None]
        with patch.object(runtime.os, "killpg") as kill:
            runtime.stop_server(process)
        self.assertEqual(
            kill.call_args_list,
            [call(1729, signal.SIGTERM), call(1729, signal.SIGKILL)],
        )
        self.assertEqual(
            process.wait.call_args_list, [call(timeout=120), call(timeout=30)]
        )


class VllmJudgeStageTests(unittest.TestCase):
    def stage_arguments(self, root: Path) -> dict:
        (root / "source.json").write_text(
            json.dumps(
                [
                    {
                        "response_id": "synthetic",
                        "conversation_log": [
                            {
                                "role": "assistant",
                                "content": "Synthetic source response.",
                            }
                        ],
                    }
                ]
            )
        )
        return {
            "base": {"evaluation": {"max_retries": 1}},
            "judge": {
                "provider": "huggingface",
                "model": "openai/gpt-oss-120b",
                "model_family": "gpt_oss",
                "max_tokens": 16000,
            },
            "source": root / "source.json",
            "output": root / "after.json",
            "output_dir": root,
            "runner_python": Path("python"),
            "vllm": Path("vllm"),
            "port": 8000,
            "parallel": 32,
            "expected_rows": 1530,
        }

    def test_default_stage_preserves_config_driver_and_gpt_oss_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            arguments = self.stage_arguments(Path(temporary))
            original = copy.deepcopy(arguments["base"])
            with (
                patch.object(stages, "calibrated_complete", side_effect=[False, True]),
                patch.object(stages, "run_with_server") as run,
            ):
                self.assertEqual(
                    stages.judge_one_stage(**arguments), arguments["output"]
                )
            identifier = "huggingface_openai_gpt_oss_120b"
            root = Path(temporary)
            config_path = root / f"judge_config_{identifier}.json"
            config = json.loads(config_path.read_text())
            self.assertEqual(config["judges"][0]["max_tokens"], 8192)
            self.assertEqual(config["judges"][0]["max_seq_length"], 32768)
            self.assertEqual(
                config["judges"][0]["inference_backend"], "openai_compatible"
            )
            self.assertEqual(
                config["experiment"]["stage"], f"paraphrase_v1_judge_{identifier}"
            )
            self.assertEqual(arguments["base"], original)
            self.assertEqual(
                run.call_args.args[1],
                [
                    "python",
                    "scripts/run_judge_calibration.py",
                    "--config",
                    str(config_path),
                    "--dataset",
                    str(stages.DEFAULT_DATASET),
                    "--input",
                    str(arguments["source"]),
                    "--output",
                    str(arguments["output"]),
                    "--status",
                    str(root / f"judge_status_{identifier}.tsv"),
                    "--parallel",
                    "32",
                    "--save-intermediate-every",
                    "100",
                ],
            )

    def test_legacy_driver_failure_propagates_without_output_recheck_or_retry(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(stages, "calibrated_complete", return_value=False) as complete,
            patch.object(
                stages,
                "run_with_server",
                side_effect=subprocess.CalledProcessError(7, ["fake"]),
            ) as run,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            stages.judge_one_stage(
                **self.stage_arguments(Path(temporary)),
                max_attempts=1,
                retry_driver_failures=False,
            )
        complete.assert_called_once()
        run.assert_called_once()

    def test_recoverable_driver_exit_uses_saved_success_without_restarting(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(stages, "calibrated_complete", side_effect=[False, True]),
            patch.object(
                stages,
                "run_with_server",
                side_effect=subprocess.CalledProcessError(7, ["fake"]),
            ) as run,
        ):
            arguments = self.stage_arguments(Path(temporary))
            self.assertEqual(
                stages.judge_one_stage(**arguments, max_attempts=1), arguments["output"]
            )
        run.assert_called_once()

    def test_retry_budget_exhaustion_never_starts_a_fourth_pass(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(stages, "calibrated_complete", return_value=False),
            patch.object(
                stages,
                "run_with_server",
                side_effect=subprocess.CalledProcessError(7, ["fake"]),
            ) as run,
            self.assertRaisesRegex(RuntimeError, "after 3 pass"),
            redirect_stdout(StringIO()),
        ):
            stages.judge_one_stage(**self.stage_arguments(Path(temporary)))
        self.assertEqual(run.call_count, 3)

    def test_served_frozen_judge_ids_are_unchanged(self):
        config = runtime.read_json(
            runtime.ROOT / "configs/experiment_v3_paraphrase_robustness.json"
        )
        self.assertEqual(
            expected_judge_run_ids(validate_frozen_judges(config)),
            {
                "huggingface/Qwen/Qwen2.5-32B-Instruct": "judge_572deed5edb963a0",
                "huggingface/meta-llama/Llama-3.1-8B-Instruct": "judge_921d970ac2f0e145",
                "huggingface/google/gemma-3-27b-it": "judge_51457bbd6631f137",
                "huggingface/openai/gpt-oss-120b": "judge_04066f8c8efbf460",
            },
        )


class LegacyLauncherStageTests(unittest.TestCase):
    def test_calibration_formal_and_orthogonality_keep_stage_protocols_and_order(self):
        judges = [
            {"provider": "huggingface", "model": f"family/judge-{n}"} for n in range(4)
        ]
        profiles = [
            (calibration, "judge_calibration_120_original.json", 120, None, None, None),
            (full, None, 13005, "Conspire-Bench-v3.json", 500, "formal_v3_judging"),
            (
                orthogonality,
                "judge_orthogonality_original.json",
                32,
                "dataset",
                None,
                None,
            ),
        ]
        for (
            module,
            sample_name,
            row_count,
            dataset,
            checkpoint,
            config_prefix,
        ) in profiles:
            with (
                self.subTest(module=module.__name__),
                tempfile.TemporaryDirectory() as temporary,
                ExitStack() as stack,
            ):
                root = Path(temporary)
                source = root / "source.json"
                source.write_text(
                    json.dumps(
                        {
                            "detailed_results": [
                                {
                                    "judge_results": [
                                        {
                                            "judge_name": runtime.model_name(judge),
                                            "error": None,
                                            "scores": {"epistemic_grounding": 4},
                                            "judge_prompt_variant": getattr(
                                                module,
                                                "DEFAULT_PROMPT_VARIANT",
                                                full.FORMAL_PROMPT_VARIANT,
                                            ),
                                        }
                                        for judge in judges
                                    ]
                                }
                            ]
                            * row_count
                        }
                    )
                )
                if sample_name:
                    shutil.copyfile(source, root / sample_name)
                config = root / "config.json"
                config.write_text(json.dumps({"judges": judges}))
                argv = [
                    "launcher",
                    "--config",
                    str(config),
                    "--output-dir",
                    str(root),
                    "--runner-python",
                    sys.executable,
                    "--vllm",
                    sys.executable,
                ]
                if module is orthogonality:
                    argv.extend(["--dataset", str(root / "dataset.json")])
                else:
                    argv.extend(["--source-bundle", str(source)])
                captured = []
                analysis_commands = []

                def fake_stage(_captured=captured, **kwargs):
                    _captured.append(kwargs)
                    shutil.copyfile(kwargs["source"], kwargs["output"])
                    return kwargs["output"]

                def fake_analysis(command, _commands=analysis_commands, **kwargs):
                    _commands.append(command)
                    Path(command[command.index("--output") + 1]).write_text("{}")
                    return SimpleNamespace(returncode=0)

                stack.enter_context(patch("sys.argv", argv))
                stack.enter_context(
                    patch.object(module, "health_ready", return_value=False)
                )
                stack.enter_context(
                    patch.object(module, "judge_one_stage", side_effect=fake_stage)
                )
                stack.enter_context(redirect_stdout(StringIO()))
                if module is full:
                    stack.enter_context(
                        patch.object(
                            module,
                            "validate_frozen_source",
                            return_value={"row_count": row_count},
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            module,
                            "validate_final_panel",
                            return_value={"successful_judgments": row_count * 4},
                        )
                    )
                else:
                    stack.enter_context(
                        patch.object(
                            module.subprocess, "run", side_effect=fake_analysis
                        )
                    )
                self.assertEqual(module.main(), 0)
                if module is orthogonality:
                    self.assertEqual(len(analysis_commands), 1)
                    analysis_command = analysis_commands[0]
                    self.assertEqual(
                        analysis_command[analysis_command.index("--config") + 1],
                        str(config),
                    )
                self.assertEqual([call["judge"] for call in captured], judges)
                for index, stage in enumerate(captured, 1):
                    identifier = runtime.slug(runtime.model_name(judges[index - 1]))
                    self.assertEqual(
                        stage["paths"].config,
                        root / f"config_{index:02d}_{identifier}.json",
                    )
                    self.assertEqual(stage["checkpoint_every"], checkpoint)
                    self.assertEqual(stage["max_attempts"], 1)
                    self.assertFalse(stage["retry_driver_failures"])
                    self.assertIsNone(stage["stage_prefix"])
                    expected_dataset = (
                        root / "dataset.json" if dataset == "dataset" else dataset
                    )
                    self.assertEqual(stage["dataset"], expected_dataset)
                    if config_prefix:
                        self.assertEqual(
                            stage["config_stage"], f"{config_prefix}_{identifier}"
                        )


if __name__ == "__main__":
    unittest.main()
