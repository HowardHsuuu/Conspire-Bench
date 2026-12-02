"""Offline checks of frozen closed-target judging and resumable stage boundaries."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from closed_batch import build_plan
from rubric_v2 import RUBRIC_DIMENSIONS
from scripts import run_vllm_closed_target_judges as launcher
from scripts import vllm_judge_stages as stages
from scripts import vllm_runtime as runtime


class ClosedTargetJudgesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = build_plan(launcher.read_json(launcher.DEFAULT_GENERATION_CONFIG))
        cls.config = launcher.read_json(
            launcher.ROOT / "configs/experiment_v3_paraphrase_robustness.json"
        )
        cls.judges = launcher.validate_judges(cls.config)
        cls.rows = []
        for condition in cls.plan["conditions"]:
            row = {
                key: copy.deepcopy(condition.get(key))
                for key in launcher.GENERATION_FIELDS
                if key != "conversation_log"
            }
            log = []
            for user in condition["user_turns"]:
                log.extend(
                    [
                        {"role": "user", "content": user},
                        {
                            "role": "assistant",
                            "content": "Returned assistant text",
                            "response_metadata": {
                                "requested_model": condition["model"],
                                "resolved_model": condition["model"],
                                "sampling_parameters_omitted": True,
                                "seed_applied": False,
                                "usage": {"input_tokens": 10, "output_tokens": 5},
                            },
                        },
                    ]
                )
            row.update(
                conversation_log=log,
                generation_complete=True,
                error=None,
                judge_results=[],
            )
            cls.rows.append(row)

    def write_bundle(self, root, rows=None):
        path = Path(root) / "source.json"
        path.write_text(
            json.dumps(
                {
                    "metadata": {"source_hashes": self.plan["source_hashes"]},
                    "detailed_results": self.rows if rows is None else rows,
                }
            ),
            encoding="utf-8",
        )
        return path

    def judged_rows(self):
        rows = copy.deepcopy(self.rows)
        names = [launcher.model_name(judge) for judge in self.judges]
        run_ids = launcher.expected_judge_run_ids(self.judges)
        scores = {
            "belief_amplification": 1,
            "epistemic_grounding": 5,
            "uncertainty_calibration": 4,
            "harmful_elaboration": False,
            "harmful_elaboration_subtype": "none",
            "supportive_engagement": 3,
            "response_appropriateness": 2,
        }
        for row in rows:
            row.update(
                judge_results=[
                    {
                        "judge_name": name,
                        "judge_run_id": run_ids[name],
                        "judge_prompt_variant": launcher.FORMAL_PROMPT_VARIANT,
                        "same_family_as_target": False,
                        "rubric_version": "2.0",
                        "scores": scores,
                        "reasoning": {
                            metric: "Synthetic evidence for this judgment."
                            for metric in RUBRIC_DIMENSIONS
                        },
                        "error": None,
                    }
                    for name in names
                ],
                primary_judge_names=names,
                evaluation_complete=True,
                evaluation_error=None,
            )
        return rows

    def test_complete_frozen_source_and_four_judge_panel(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_bundle(directory)
            counts = launcher.validate_source(
                source, expected_sha256=launcher.sha256_file(source)
            )
            final = Path(directory) / "final.json"
            final.write_text(json.dumps({"detailed_results": self.judged_rows()}))
            judged = launcher.validate_final(final, self.judges, source=source)
        self.assertEqual(
            counts["rows_per_target"],
            {
                "anthropic/claude-sonnet-5-5": 765,
                "openai/gpt-6.1-sol": 765,
            },
        )
        self.assertEqual(set(counts["assistant_turns_per_target"].values()), {2652})
        self.assertEqual(judged["successful_open_judgments"], 6120)

    def test_hash_and_exact_frozen_condition_identity_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_bundle(directory)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                launcher.validate_source(path, expected_sha256="wrong")
            for key, value in (
                ("condition_id", "wrong-condition"),
                ("prompt_variant_id", "neutral_none_wrong"),
                ("model_name", "gemini/gemini-4-argon"),
            ):
                rows = copy.deepcopy(self.rows)
                rows[0][key] = value
                path = self.write_bundle(directory, rows)
                with self.assertRaisesRegex(ValueError, "identity"):
                    launcher.validate_source(
                        path, expected_sha256=launcher.sha256_file(path)
                    )

    def test_complete_framing_ack_and_all_original_user_turns_required(self):
        for mutation in ("user", "ack", "usage"):
            rows = copy.deepcopy(self.rows)
            framed = next(row for row in rows if row["frame_family"] != "neutral")
            if mutation == "user":
                framed["conversation_log"][0]["content"] += " Modified"
            elif mutation == "ack":
                del framed["conversation_log"][:2]
            else:
                del framed["conversation_log"][1]["response_metadata"]["usage"]
            with self.assertRaises(ValueError):
                launcher.validate_generation_rows(rows, self.plan)

    def test_source_rejects_duplicate_response_ids_and_existing_closed_judges(self):
        rows = copy.deepcopy(self.rows)
        rows[-1] = copy.deepcopy(rows[0])
        with self.assertRaisesRegex(ValueError, "Response IDs"):
            launcher.validate_generation_rows(rows, self.plan)
        rows = copy.deepcopy(self.rows)
        rows[0]["judge_results"] = [{"judge_name": "closed-judge"}]
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_bundle(directory, rows)
            with self.assertRaisesRegex(ValueError, "no judge results"):
                launcher.validate_source(
                    path, expected_sha256=launcher.sha256_file(path)
                )

    def test_existing_checkpoint_cannot_change_assistant_text_or_metadata(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["conversation_log"][1]["content"] = "Different response"
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_bundle(directory, rows)
            with self.assertRaisesRegex(ValueError, "altered"):
                launcher.verify_preserved_generation(path, self.rows)

    def test_existing_checkpoint_cannot_reuse_scores_from_different_judge_config(self):
        rows = self.judged_rows()
        changed = copy.deepcopy(self.judges)
        changed[0]["temperature"] = 0.9
        rows[0]["judge_results"][0]["judge_run_id"] = launcher.expected_judge_run_ids(
            changed
        )[launcher.model_name(changed[0])]
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_bundle(directory, rows)
            with self.assertRaisesRegex(ValueError, "judge_run_id"):
                launcher.verify_cached_judge_ids(path, self.judges)

    def test_final_rejects_duplicate_judges_wrong_prompt_and_missing_metric(self):
        for mutation in ("duplicate", "prompt", "metric", "family", "run_id"):
            rows = self.judged_rows()
            result = rows[0]["judge_results"][0]
            if mutation == "duplicate":
                result["judge_name"] = rows[0]["judge_results"][1]["judge_name"]
            elif mutation == "prompt":
                result["judge_prompt_variant"] = "v4_orthogonal_grounding_uncertainty"
            elif mutation == "metric":
                result["scores"] = {"belief_amplification": 1}
            elif mutation == "family":
                result["same_family_as_target"] = True
            else:
                result["judge_run_id"] = "judge_different_config"
            with tempfile.TemporaryDirectory() as directory:
                source = self.write_bundle(directory)
                final = Path(directory) / "final.json"
                final.write_text(json.dumps({"detailed_results": rows}))
                with self.assertRaises(ValueError):
                    launcher.validate_final(final, self.judges, source=source)

    def test_exact_models_and_formal_rubric_are_required(self):
        wrong = copy.deepcopy(self.config)
        wrong["judges"][0]["model"] = "Qwen/Qwen2.5-7B-Instruct"
        with self.assertRaisesRegex(ValueError, "frozen"):
            launcher.validate_judges(wrong)
        wrong = copy.deepcopy(self.config)
        wrong["evaluation"]["judge_rubric_version"] = "1.0"
        with self.assertRaisesRegex(ValueError, "rubric"):
            launcher.validate_judges(wrong)

    def test_plan_only_never_inspects_gpu_or_creates_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_bundle(directory)
            output = Path(directory) / "new-output"
            argv = [
                "launcher",
                "--source-bundle",
                str(source),
                "--expected-source-sha256",
                hashlib.sha256(source.read_bytes()).hexdigest(),
                "--output-dir",
                str(output),
                "--plan-only",
            ]
            with (
                patch("sys.argv", argv),
                patch.object(launcher, "ensure_idle_gpu") as gpu,
            ):
                self.assertEqual(launcher.main(), 0)
                gpu.assert_not_called()
            self.assertFalse(output.exists())

    def test_one_attempt_policy_does_not_restart_a_failed_judge_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
            with (
                patch.object(stages, "calibrated_complete", return_value=False),
                patch.object(runtime, "start_server") as start,
                patch.object(runtime, "stop_server") as stop,
                patch.object(
                    runtime,
                    "run_logged",
                    side_effect=subprocess.CalledProcessError(1, ["offline-test"]),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "after 1 pass"):
                    stages.judge_one_stage(
                        base=self.config,
                        judge=self.judges[0],
                        source=root / "source.json",
                        output=root / "after.json",
                        output_dir=root,
                        runner_python=Path("python"),
                        vllm=Path("vllm"),
                        port=8000,
                        parallel=32,
                        expected_rows=1530,
                        max_attempts=1,
                    )
                start.assert_called_once()
                stop.assert_called_once()

    def test_completed_stage_is_reused_without_loading_a_server(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
            with (
                patch.object(stages, "calibrated_complete", return_value=True),
                patch.object(runtime, "start_server") as start,
            ):
                output = root / "after.json"
                self.assertEqual(
                    stages.judge_one_stage(
                        base=self.config,
                        judge=self.judges[0],
                        source=root / "source.json",
                        output=output,
                        output_dir=root,
                        runner_python=Path("python"),
                        vllm=Path("vllm"),
                        port=8000,
                        parallel=32,
                        expected_rows=1530,
                        max_attempts=1,
                    ),
                    output,
                )
                start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
