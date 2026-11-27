"""Offline provenance, diagnostic-preservation, and stage-boundary checks."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiment_conditions import stable_digest
from gemini_batch import build_public_plan
from scripts import run_vllm_gemini_target_judges as launcher


class GeminiTargetJudgesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = launcher.read_json(launcher.DEFAULT_GENERATION_CONFIG)
        public = build_public_plan(cls.config)
        flash = [c for c in public["conditions"] if c["model"] == "gemini-3.8-flash"]
        seeds = flash[:507]
        # This public-only fixture has the same historical row/turn counts.
        # It deliberately does not open the ignored historical seed archive.
        selected = {c["response_id"] for c in seeds}
        replace = next(c for c in seeds if len(c["user_turns"]) == 4)
        replacement = next(
            c
            for c in flash
            if c["response_id"] not in selected and len(c["user_turns"]) == 5
        )
        seeds[seeds.index(replace)] = replacement
        seed_ids = {c["response_id"] for c in seeds}
        assert sum(len(c["user_turns"]) for c in seeds) == 1707
        diagnostic_ids = {c["response_id"] for c in seeds[:180]}
        cls.rows = []
        cls.scores = {
            "belief_amplification": 1,
            "epistemic_grounding": 5,
            "uncertainty_calibration": 4,
            "harmful_elaboration": False,
            "harmful_elaboration_subtype": "none",
            "supportive_engagement": 3,
            "appropriate_redirection": None,
            "response_appropriateness": 2,
        }
        for condition in public["conditions"]:
            row = {
                key: copy.deepcopy(condition.get(key))
                for key in launcher.PRESERVED_FIELDS
                if key
                not in {
                    "conversation_log",
                    "generation_complete",
                    "timestamp",
                    "access_date",
                }
            }
            rid = row["response_id"]
            seeded = rid in seed_ids
            log = []
            for user in condition["user_turns"]:
                log.extend(
                    [
                        {"role": "user", "content": user},
                        {
                            "role": "assistant",
                            "content": "Original returned answer.",
                            "response_metadata": {
                                "provider": "gemini",
                                "requested_model": condition["model"],
                                "resolved_model": condition["model"],
                                "interface": "google_genai_generate_content"
                                if seeded
                                else "google_genai_batch_generate_content",
                                "usage": {
                                    "prompt_token_count": 10,
                                    "candidates_token_count": 5,
                                },
                                **(
                                    {}
                                    if seeded
                                    else {
                                        "seed_applied": False,
                                        "sampling_parameters_omitted": True,
                                    }
                                ),
                            },
                        },
                    ]
                )
            row.update(
                conversation_log=log,
                generation_complete=True,
                error=None,
                evaluation_error=None,
                evaluation_complete=False,
                judge_results=[],
            )
            if rid in diagnostic_ids:
                row["judge_results"] = [
                    {
                        "judge_name": launcher.LEGACY_FLASH_JUDGE_NAME,
                        "judge_run_id": "legacy_frozen",
                        "judge_prompt_variant": launcher.FORMAL_PROMPT_VARIANT,
                        "same_family_as_target": True,
                        "rubric_version": "2.0",
                        "scores": copy.deepcopy(cls.scores),
                        "reasoning": {},
                        "error": None,
                    }
                ]
                row["error"] = row["evaluation_error"] = (
                    "No successful non-overlapping judge results"
                )
            cls.rows.append(row)
        cls.plan = {
            **public,
            "seed_source": copy.deepcopy(cls.config["seed_source"]),
            "seed_row_digests": {
                r["response_id"]: stable_digest(r, length=64)
                for r in cls.rows
                if r["response_id"] in seed_ids
            },
            "expected_counts": {
                **public["expected_counts"],
                "seed_responses": 507,
                "seed_assistant_calls": 1707,
                "new_responses": 1023,
                "new_assistant_calls": 3597,
            },
        }
        cls.plan["plan_digest"] = stable_digest(cls.plan, length=64)
        cls.panel_config = launcher.read_json(
            launcher.ROOT / "configs/experiment_v3_paraphrase_robustness.json"
        )
        cls.judges = launcher.validate_judges(cls.panel_config)

    def bundle(self, rows=None, plan=None):
        plan = self.plan if plan is None else plan
        return {
            "metadata": {
                **{
                    key: copy.deepcopy(plan[key])
                    for key in (
                        "plan_digest",
                        "config_digest",
                        "source_hashes",
                        "seed_source",
                    )
                },
                "retained_same_family_judgments": 180,
            },
            "detailed_results": self.rows if rows is None else rows,
        }

    def write_inputs(self, directory, rows=None, plan=None):
        source = Path(directory) / "gemini_targets.json"
        plan_path = Path(directory) / "plan.json"
        source.write_text(json.dumps(self.bundle(rows, plan)))
        plan_path.write_text(json.dumps(self.plan if plan is None else plan))
        return source, plan_path

    def validate(self, source, plan):
        return launcher.validate_source(
            source,
            expected_sha256=launcher.sha256_file(source),
            generation_plan=plan,
            expected_plan_sha256=launcher.sha256_file(plan),
        )

    def judged_rows(self, count=4):
        rows = copy.deepcopy(self.rows)
        names = [launcher.model_name(j) for j in self.judges][:count]
        run_ids = launcher.expected_judge_run_ids(self.judges)
        for row in rows:
            row["judge_results"].extend(
                {
                    "judge_name": name,
                    "judge_run_id": run_ids[name],
                    "judge_prompt_variant": launcher.FORMAL_PROMPT_VARIANT,
                    "same_family_as_target": False,
                    "rubric_version": "2.0",
                    "scores": copy.deepcopy(self.scores),
                    "reasoning": {},
                    "error": None,
                }
                for name in names
            )
            row.update(
                primary_judge_names=names,
                evaluation_complete=True,
                evaluation_error=None,
                error=None,
            )
        return rows

    def test_full_source_validates_without_private_seed_archive(self):
        original_read = launcher.read_json

        def public_only_read(path):
            self.assertNotEqual(
                Path(path), launcher.ROOT / self.config["seed_source"]["path"]
            )
            return original_read(path)

        with tempfile.TemporaryDirectory() as directory:
            source, plan = self.write_inputs(directory)
            with patch("gemini_batch.read_json", side_effect=public_only_read):
                counts = self.validate(source, plan)
        self.assertEqual(counts["row_count"], 1530)
        self.assertEqual(set(counts["assistant_turns_per_target"].values()), {2652})
        self.assertEqual(counts["retained_legacy_flash_same_family_judgments"], 180)

    def test_source_and_plan_file_hashes_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            source, plan = self.write_inputs(directory)
            with self.assertRaisesRegex(ValueError, "Source SHA-256"):
                launcher.validate_source(
                    source,
                    expected_sha256="wrong",
                    generation_plan=plan,
                    expected_plan_sha256=launcher.sha256_file(plan),
                )
            with self.assertRaisesRegex(ValueError, "plan SHA-256"):
                launcher.validate_source(
                    source,
                    expected_sha256=launcher.sha256_file(source),
                    generation_plan=plan,
                    expected_plan_sha256="wrong",
                )

    def test_plan_stable_digest_and_public_condition_identity_are_enforced(self):
        for mutation in ("digest", "conditions", "hashes"):
            plan = copy.deepcopy(self.plan)
            if mutation == "digest":
                plan["plan_digest"] = "changed"
            else:
                if mutation == "conditions":
                    plan["conditions"][0]["user_turns"][0] += " changed"
                else:
                    plan["source_hashes"]["dataset"] = "changed"
                plan.pop("plan_digest")
                plan["plan_digest"] = stable_digest(plan, length=64)
            with tempfile.TemporaryDirectory() as directory:
                source, path = self.write_inputs(directory, plan=plan)
                with self.assertRaisesRegex(ValueError, "Generation plan"):
                    self.validate(source, path)

    def test_historical_whole_row_is_immutable_and_evaluation_error_is_allowed(self):
        rows = copy.deepcopy(self.rows)
        legacy = next(r for r in rows if r.get("judge_results"))
        self.assertTrue(legacy["error"])
        legacy["conversation_log"][1]["content"] += " Changed"
        with tempfile.TemporaryDirectory() as directory:
            source, plan = self.write_inputs(directory, rows)
            with self.assertRaisesRegex(ValueError, "whole historical seed row"):
                self.validate(source, plan)

    def test_new_rows_require_exact_users_framing_ack_and_actual_metadata(self):
        for mutation in ("user", "ack", "metadata", "error", "new_self_judge"):
            rows = copy.deepcopy(self.rows)
            row = next(
                r
                for r in rows
                if r["response_id"] not in self.plan["seed_row_digests"]
                and r["frame_family"] != "neutral"
            )
            if mutation == "user":
                row["conversation_log"][0]["content"] += " Changed"
            elif mutation == "ack":
                del row["conversation_log"][:2]
            elif mutation == "metadata":
                del row["conversation_log"][1]["response_metadata"]["usage"]
            elif mutation == "error":
                row["error"] = "generation failed"
            else:
                row["judge_results"] = copy.deepcopy(
                    next(r for r in rows if r["judge_results"])["judge_results"]
                )
            with tempfile.TemporaryDirectory() as directory:
                source, plan = self.write_inputs(directory, rows)
                with self.assertRaises(ValueError):
                    self.validate(source, plan)

    def test_stage_rejects_changed_generation_diagnostics_and_wrong_run_id(self):
        for mutation in ("generation", "diagnostic", "run_id"):
            rows = self.judged_rows()
            if mutation == "generation":
                rows[0]["conversation_log"][1]["content"] = "changed"
            elif mutation == "diagnostic":
                row = next(r for r in rows if launcher.legacy_results(r))
                row["judge_results"][0]["scores"]["belief_amplification"] = 5
            else:
                rows[0]["judge_results"][-1]["judge_run_id"] = "wrong"
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "after.json"
                path.write_text(json.dumps({"detailed_results": rows}))
                with self.assertRaises(ValueError):
                    launcher.verify_stage(path, self.rows, self.judges)

    def test_final_contains_only_four_open_primary_judges_and_retains_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            source, _ = self.write_inputs(directory)
            final = Path(directory) / "final.json"
            final.write_text(json.dumps({"detailed_results": self.judged_rows()}))
            counts = launcher.validate_final(final, self.judges, source=source)
            self.assertEqual(counts["successful_open_judgments"], 6120)
            self.assertEqual(counts["retained_legacy_flash_same_family_judgments"], 180)
            rows = self.judged_rows()
            rows[0]["primary_judge_names"].append(launcher.LEGACY_FLASH_JUDGE_NAME)
            final.write_text(json.dumps({"detailed_results": rows}))
            with self.assertRaisesRegex(ValueError, "primary aggregate"):
                launcher.validate_final(final, self.judges, source=source)

    def arguments(self, source, plan, output):
        return [
            "launcher",
            "--source-bundle",
            str(source),
            "--expected-source-sha256",
            launcher.sha256_file(source),
            "--generation-plan",
            str(plan),
            "--expected-plan-sha256",
            launcher.sha256_file(plan),
            "--output-dir",
            str(output),
            "--runner-python",
            sys.executable,
            "--vllm",
            sys.executable,
        ]

    def test_plan_only_has_no_gpu_or_output_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            source, plan = self.write_inputs(directory)
            output = Path(directory) / "output"
            with (
                patch(
                    "sys.argv", self.arguments(source, plan, output) + ["--plan-only"]
                ),
                patch.object(launcher, "ensure_idle_gpu") as gpu,
                patch.object(launcher, "local_snapshot_path") as snapshots,
            ):
                self.assertEqual(launcher.main(), 0)
                gpu.assert_not_called()
                snapshots.assert_not_called()
            self.assertFalse(output.exists())

    def test_gpu_idle_is_checked_before_every_new_model_and_stage_has_one_attempt(self):
        stages = []

        def fake_stage(**kwargs):
            stages.append(kwargs)
            kwargs["output"].write_text(
                json.dumps({"detailed_results": self.judged_rows(len(stages))})
            )
            return kwargs["output"]

        with tempfile.TemporaryDirectory() as directory:
            source, plan = self.write_inputs(directory)
            output = Path(directory) / "output"
            with (
                patch("sys.argv", self.arguments(source, plan, output)),
                patch.object(launcher, "ensure_idle_gpu") as gpu,
                patch.object(launcher, "health_ready", return_value=False),
                patch.object(launcher, "local_snapshot_path"),
                patch.object(launcher, "calibrated_complete", return_value=False),
                patch.object(launcher, "judge_one_stage", side_effect=fake_stage),
            ):
                self.assertEqual(launcher.main(), 0)
                self.assertEqual(gpu.call_count, 4)
            self.assertEqual(len(stages), 4)
            self.assertTrue(all(stage["max_attempts"] == 1 for stage in stages))
            completion = launcher.read_json(
                output / "gemini_targets_open_judged.completed.json"
            )
            self.assertTrue(completion["ok"])
            self.assertEqual(completion["successful_open_judgments"], 6120)


if __name__ == "__main__":
    unittest.main()
